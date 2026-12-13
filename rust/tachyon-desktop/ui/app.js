"use strict";

const invoke = (cmd, args) => window.__TAURI__.core.invoke(cmd, args);
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const { esc } = window.chatCore;
const gb = (b) => `${(b / 1e9).toFixed(b >= 1e11 ? 0 : 1)} GB`;
const bytes = (b) => (b >= 1e9 ? gb(b) : b >= 1e6 ? `${Math.round(b / 1e6)} MB` : `${Math.round(b / 1e3)} KB`);
const dur = (s) => (s < 60 ? `${s} s` : s < 3600 ? `${Math.floor(s / 60)} min` : `${Math.floor(s / 3600)} h ${Math.floor((s % 3600) / 60)} min`);
const errText = (e) => (typeof e === "string" ? e : e?.message || JSON.stringify(e));

/* A one-line error as text: an error may quote a path or a server's own
   words, and those never need to be HTML. */
function errorText(text) {
  const d = document.createElement("div");
  d.className = "small";
  d.style.color = "var(--signal-err)";
  d.textContent = String(text ?? "");
  return d;
}

const S = {
  page: "chat",
  snap: null,
  schema: null,
  saved: null,
  draft: null,
  profileView: null,
  logsNext: 0,
  logLines: [],
  models: null,
  agents: null,
  prefs: null,
  smoke: null,
  closedNotices: new Set(),
  seenNotices: new Set(),
  chats: [],
  chatActive: null,
  chatBusy: null,
  history: [],
  bench: null,
  benchRun: null,
};

const PHASE = { stopped: "Stopped", starting: "Loading", ready: "Ready", stopping: "Stopping", failed: "Failed", external: "Running" };
const ICON = {
  copy: '<svg viewBox="0 0 16 16"><rect x="5" y="5" width="8.5" height="8.5" rx="1.5"/><path d="M10.5 5V3.5A1.5 1.5 0 0 0 9 2H3.5A1.5 1.5 0 0 0 2 3.5V9a1.5 1.5 0 0 0 1.5 1.5H5"/></svg>',
  folder: '<svg viewBox="0 0 16 16"><path d="M2 4.5A1.5 1.5 0 0 1 3.5 3h3l1.5 1.5h4.5A1.5 1.5 0 0 1 14 6v5.5a1.5 1.5 0 0 1-1.5 1.5h-9A1.5 1.5 0 0 1 2 11.5z"/></svg>',
  ext: '<svg viewBox="0 0 16 16"><path d="M9 2.5h4.5V7M13.5 2.5 7.5 8.5M11.5 9.5v3a1 1 0 0 1-1 1h-7a1 1 0 0 1-1-1v-7a1 1 0 0 1 1-1h3"/></svg>',
  play: '<svg viewBox="0 0 16 16"><path d="M5 3.5v9l7-4.5z"/></svg>',
  term: '<svg viewBox="0 0 16 16"><path d="m3.5 5 3 3-3 3M8.5 11h4"/></svg>',
};

/* The DOM morph is chat-core.js's: keeps nodes, focus and folds stable. */
const morph = window.chatCore.morph;

/* Voice (ui/voice.js): dictation and talk, one module on every surface. */
Voice.init({ surface: "desktop", toast: (message) => toast(message, { kind: "error" }) });

/* ---------- notices, dialogs, clipboard ---------- */
/* toast.js draws them. The server's notices (the snapshot) are mirrored into
   it by key on every tick; one the person closed stays closed until the
   server stops listing it. */
const NOTICE_ACTION = {
  "start-force": ["Start anyway", () => startServer(true)],
  restart: ["Restart now", () => run(() => invoke("server_restart"), "Restarting the server.")],
  "stop-server": ["Stop server", () => run(() => invoke("server_stop"))],
  update: ["Details", () => go("prefs")],
};
function renderToasts() {
  const notices = S.snap?.notices || [];
  const listed = new Set();
  for (const n of notices) {
    const key = `n${n.id}`;
    listed.add(key);
    if (S.closedNotices.has(n.id)) continue;
    if (n.level === "info" && !n.action && !S.seenNotices.has(n.id)) {
      S.seenNotices.add(n.id);
      setTimeout(() => invoke("notice_dismiss", { id: n.id }), 6000);
    }
    const act = NOTICE_ACTION[n.action];
    toast(n.text, {
      key,
      kind: n.level,
      timeout: 0,
      actions: act ? [{ label: act[0], run: act[1] }] : [],
      onDismiss: () => {
        S.closedNotices.add(n.id);
        invoke("notice_dismiss", { id: n.id }).then(tick);
      },
    });
  }
  for (const key of toast.keys()) if (key.startsWith("n") && !listed.has(key)) toast.dismiss(key);
}

function ask({ title, body = "", ok = "OK", danger = false, input = null, cancel = "Cancel" }) {
  const d = $("#dialog");
  d.innerHTML = `<form method="dialog">
    <h2>${esc(title)}</h2>
    ${body ? `<div class="muted selectable">${body}</div>` : ""}
    ${input ? `<input type="text" name="v" style="width:100%;margin-top:12px" value="${esc(input.value || "")}" placeholder="${esc(input.placeholder || "")}">` : ""}
    <div class="acts">
      ${cancel ? `<button class="btn" value="cancel">${esc(cancel)}</button>` : ""}
      <button class="btn ${danger ? "danger" : "primary"}" value="ok">${esc(ok)}</button>
    </div></form>`;
  return new Promise((resolve) => {
    d.onclose = () => resolve(d.returnValue === "ok" ? (input ? $("input", d).value : true) : null);
    d.showModal();
    if (input) $("input", d).select();
  });
}

async function copy(text) {
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const ta = document.createElement("textarea");
    ta.value = text;
    document.body.appendChild(ta);
    ta.select();
    document.execCommand("copy");
    ta.remove();
  }
  toast("Copied.", { timeout: 1500 });
}

async function run(fn, ok) {
  try {
    const r = await fn();
    const msg = typeof ok === "function" ? ok(r) : ok;
    if (msg) toast(msg);
    return r;
  } catch (e) {
    toast(errText(e), { kind: "error", timeout: 9000 });
    return undefined;
  } finally {
    tick();
  }
}

/* ---------- chrome ---------- */
// Page ids are internal; the names below are what the user reads (the sidebar in index.html says the same).
const TITLES = { chat: "Chat", agent: "Agent", models: "Models", server: "Server", settings: "Server settings", agents: "Integrations", logs: "Log", prefs: "Settings" };
const ORDER = ["chat", "agent", "models", "server", "settings", "agents", "logs"];
function go(page) {
  S.page = page;
  $$(".nav").forEach((b) => b.classList.toggle("active", b.dataset.page === page));
  for (const p of Object.keys(TITLES)) $(`#page-${p}`).hidden = p !== page;
  $("#page-title").textContent = TITLES[page];
  PAGES[page].show?.();
}
$$(".nav").forEach((b) => b.addEventListener("click", () => go(b.dataset.page)));

$("#profile-select").addEventListener("change", async (e) => {
  await run(() => invoke("profile_select", { name: e.target.value }));
  S.saved = null;
  if (S.page === "settings") PAGES.settings.show();
});

function renderChrome() {
  const s = S.snap;
  if (!s) return;
  const v = s.server;
  const chip = $("#status-chip");
  const w = s.worker?.phase;
  const asWorker = ["starting", "ready", "stopping"].includes(w) && ["stopped", "failed"].includes(v.phase);
  chip.className = `status-chip s-${asWorker ? (w === "ready" ? "ready" : "starting") : v.phase}`;
  $(".text", chip).textContent = asWorker ? "Mesh worker" : PHASE[v.phase] || v.phase;
  const sel = $("#profile-select");
  if (document.activeElement !== sel) {
    const opts = s.profiles.map((p) => `<option ${p === s.profile ? "selected" : ""}>${esc(p)}</option>`).join("");
    if (sel.dataset.opts !== opts) { sel.innerHTML = opts; sel.dataset.opts = opts; }
    sel.value = s.profile;
  }
  const active = s.downloads.filter((d) => d.phase === "downloading" && d.total > 0);
  const done = active.reduce((a, d) => a + d.done, 0);
  const total = active.reduce((a, d) => a + d.total, 0);
  $("#nav-dl").textContent = total ? `${Math.floor((done * 100) / total)}%` : "";
  $("#version").textContent = `v${s.version}`;
  const banner = $("#banner");
  let msg = "";
  if (s.remote) msg = `Connected to a remote server at ${esc(s.remote)}. Start and stop it on that machine.`;
  else if (!s.cli_found && s.engine_installable) msg = `The engine is not installed. <a data-act="banner-engine">Install engine ${esc(s.version)}</a>, or set the path to an existing tachyon-cli in Settings.`;
  else if (!s.cli_found) msg = `tachyon-cli was not found${s.cli ? ` at ${esc(s.cli)}` : ""}. Build it with <code>cargo build --release -p tachyon-cli</code> or set its path in Settings.`;
  banner.hidden = !msg;
  if (msg && banner.dataset.msg !== msg) { banner.innerHTML = msg; banner.dataset.msg = msg; }
  if (!banner.dataset.wired) {
    banner.dataset.wired = "1";
    banner.addEventListener("click", (e) => {
      if (e.target.closest("[data-act=banner-engine]")) {
        go("prefs");
        setTimeout(() => prefsPage.engine(), 300);
        run(() => invoke("engine_install"), "Engine installed.").then(() => prefsPage.engine());
      }
    });
  }
  renderToasts();
}

async function tick() {
  try {
    S.snap = await invoke("snapshot");
    renderChrome();
    PAGES[S.page].tick?.();
  } catch (e) {
    console.error(e);
  }
}

/* ---------- server page ---------- */
async function startServer(force) {
  try {
    const out = await invoke("server_start", { force });
    if (!out.started && out.warnings.length) {
      const ok = await ask({ title: "Start anyway?", body: out.warnings.map(esc).join("<br><br>"), ok: "Start anyway" });
      if (ok) await startServer(true);
    }
  } catch (e) {
    toast(errText(e), { kind: "error", timeout: 10000 });
  }
  tick();
}

function metric(label, value, unit, dim = false) {
  return `<div class="metric ${dim ? "dim" : ""}"><div class="label">${label}</div><div class="value">${value}<span class="unit">${unit}</span></div></div>`;
}

function sparkChart(samples, x, total, label, series) {
  const W = 300, H = 44;
  const paths = series.map(([color, value]) => {
    let d = "", dots = "", connected = false;
    samples.forEach((s, i) => {
      const v = value(s);
      if (!Number.isFinite(v)) { connected = false; return; }
      const px = 1 + x(s, i) * (W - 2);
      const py = H - 2 - Math.min(1, v / total) * (H - 4);
      const at = `${px.toFixed(1)} ${py.toFixed(1)}`;
      d += `${connected ? "L" : "M"}${at}`;
      // A line needs two points: a sample with no valid neighbour gets a dot
      // (a zero-length round-capped stroke) so it is not lost on either side of a gap.
      if (!connected && !Number.isFinite(i + 1 < samples.length ? value(samples[i + 1]) : NaN)) dots += `M${at}h0`;
      connected = true;
    });
    return `<path class="${color}" d="${d}"/>` + (dots ? `<path class="${color} dot" d="${dots}"/>` : "");
  });
  return `<svg class="spark" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" role="img" aria-label="${esc(label)}">${paths.join("")}</svg>`;
}

/* Last hour of memory in use (line) and swap (amber), from 10 s samples. */
function spark(h, total) {
  // The slot is there from the first paint, so the chart arriving later does not move the cards below.
  if (!h || h.length < 2 || !total) return `<div class="spark-box"><div class="empty-note">The memory chart fills in after a minute or two.</div></div>`;
  const t0 = h[0].t, span = Math.max(60, h[h.length - 1].t - t0);
  const swapMax = Math.max(...h.map((s) => s.swap));
  const series = [["a", (s) => s.used]];
  if (swapMax > 1e8) series.push(["b", (s) => s.swap]);
  return `<div class="spark-box">${sparkChart(h, (s) => (s.t - t0) / span, total, "Memory over the last hour", series)}
    <div class="row small faint"><span>${dur(h[h.length - 1].t - t0)} ago</span><span class="spacer"></span><span><i class="legend-key a"></i>in use${swapMax > 1e8 ? ` <i class="legend-key b"></i>swap` : ""}</span></div></div>`;
}

function benchTrends(history) {
  const profiles = new Map();
  for (const run of history) {
    if (!profiles.has(run.profile)) profiles.set(run.profile, []);
    profiles.get(run.profile).push(run);
  }
  const metrics = [
    ["Prefill 4k, tok/s", (r) => r.prefill[0]?.tps],
    ["Prefill 16k, tok/s", (r) => r.prefill[1]?.tps],
    ["Decode, tok/s", (r) => r.decode_tps],
    ["Agent first token (cold), ms", (r) => r.agent?.cold_ttft_ms],
  ];
  return Array.from(profiles, ([profile, runs]) => {
    const charts = metrics.map(([label, value]) => {
      const samples = runs.map(value);
      const valid = samples.filter(Number.isFinite);
      const chart = valid.length ? sparkChart(samples, (_, i) => i / Math.max(1, runs.length - 1),
        Math.max(1, ...valid), label, [["a", (v) => v]]) : '<span class="faint">No samples</span>';
      return `<div><div class="small muted">${label}</div>${chart}</div>`;
    });
    return `<section><h4>${esc(profile)} · ${runs.length} ${runs.length === 1 ? "run" : "runs"}</h4><div class="metrics">${charts.join("")}</div></section>`;
  }).join("");
}

function benchCard(live) {
  const r = S.benchRun;
  const rows = (S.bench || []).slice(-6).reverse();
  const tps = (v) => (v == null ? "-" : v >= 1e6 ? `${(v / 1e6).toFixed(1)}M` : v >= 1e4 ? `${Math.round(v / 1e3)}k` : v >= 100 ? Math.round(v) : v.toFixed(1));
  const pre = (b, i) => (b.prefill[i] ? `${tps(b.prefill[i].tps)} <span class="faint">${(b.prefill[i].ttft_ms / 1000).toFixed(1)} s</span>` : "-");
  const ms = (v) => (v >= 1000 ? `${(v / 1000).toFixed(1)} s` : `${v} ms`);
  // Agent trace: the cold first turn, then the warm turns of the same conversation.
  const agent = (b) => {
    const a = b.agent;
    if (!a) return "-";
    const warm = a.warm_ttft_ms.length ? Math.max(...a.warm_ttft_ms) : null;
    return `${ms(a.cold_ttft_ms)} <span class="faint">→</span> ${warm == null ? "-" : ms(warm)}${a.cached_ratio != null ? ` <span class="faint">${Math.round(a.cached_ratio * 100)}% cached</span>` : ""}`;
  };
  return `<div class="card stack">
    <div class="row"><h3>Benchmark</h3><span class="small muted">Prefill at 4k and 16k tokens, 256 tokens of decode, then an agent trace: a 6k-token agent prompt over three turns, first token cold and warm. Takes about a minute on an Apple Silicon Mac, much longer on the cpu backend.</span><span class="spacer"></span>
      <button class="btn" data-act="bench" ${r?.pending ? "disabled" : ""}>${r?.pending ? "Running..." : "Run"}</button></div>
    ${r?.pending ? `<div class="small muted">${esc(r.step || "")}</div>` : r?.error ? `<div class="small" style="color:var(--signal-err)">${esc(r.error)}</div>` : ""}
    ${benchTrends(S.bench || [])}
    ${rows.length ? `<table class="bench"><thead><tr><th>When</th><th>Profile</th><th>Prefill 4k, tok/s</th><th>Prefill 16k, tok/s</th><th>Decode, tok/s</th><th title="Time to the first token: the first turn of an agent conversation (nothing cached), then the slowest later turn">Agent first token, cold → warm</th></tr></thead><tbody>
      ${rows.map((b) => `<tr><td>${new Date(b.at * 1000).toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" })}</td><td>${esc(b.profile)}</td><td class="mono">${pre(b, 0)}</td><td class="mono">${pre(b, 1)}</td><td class="mono">${tps(b.decode_tps)}</td><td class="mono">${agent(b)}</td></tr>`).join("")}
      </tbody></table>` : `<div class="small faint">${live ? "No runs yet." : "No runs yet. The server starts for the run."}</div>`}
  </div>`;
}

async function runBench() {
  S.benchRun = { pending: true, step: "Starting..." };
  serverPage.tick();
  const ch = new window.__TAURI__.core.Channel();
  ch.onmessage = (ev) => {
    if (ev.kind === "step") S.benchRun.step = ev.text;
    if (ev.kind === "done") {
      S.benchRun = null;
      (S.bench ||= []).push(ev.result);
      if (S.bench.length > 30) S.bench.shift(); // Match bench.json retention.
    }
    if (ev.kind === "error") S.benchRun = { error: ev.message };
    serverPage.tick();
  };
  try { await invoke("bench_run", { onEvent: ch }); } catch (e) { S.benchRun = { error: errText(e) }; }
  if (S.benchRun?.pending) S.benchRun = null;
  serverPage.tick();
}

const url_of = (s) => (s.on_demand && s.client_url ? `${s.client_url}/v1` : `${s.server.base_url}/v1`);
const span_of = (l) => (l ? `${l[0]}..${l[1]}` : "");
function workerCard(s) {
  const w = s.worker;
  if (!w) return "";
  const st = w.status || {};
  const running = ["starting", "ready", "stopping"].includes(w.phase);
  let chip = "";
  if (w.phase === "starting") chip = `<span class="chip">Starting</span>`;
  else if (w.phase === "stopping") chip = `<span class="chip">Stopping</span>`;
  else if (w.phase === "failed") chip = `<span class="chip err">Failed</span>`;
  else if (w.phase === "ready" && st.receiving) {
    const rx = st.receiving;
    const pctDone = rx.total_gb > 0 ? Math.floor((100 * rx.done_gb) / rx.total_gb) : 0;
    chip = `<span class="chip warn">Receiving layers ${span_of(rx.span)}, ${pctDone}%</span>`;
  }
  else if (w.phase === "ready" && st.loading) chip = `<span class="chip warn">Loading layers ${span_of(st.loading)}</span>`;
  else if (w.phase === "ready" && st.head) chip = `<span class="chip accent">Serving a head</span>`;
  else if (w.phase === "ready") chip = `<span class="chip ok">Listening</span>`;
  const blocked = w.issues.filter((i) => i.error);
  // A missing mesh token is not an error until the user tries to share: the card says what it needs, and shows the problem after a press.
  if (!blocked.length) S.workerTried = false;
  const showBlocked = blocked.length && S.workerTried;
  const serverBusy = s.server.owned && s.server.phase !== "stopped" && s.server.phase !== "failed";
  const button = running
    ? `<button class="btn" data-act="worker-stop" ${w.phase === "stopping" ? "disabled" : ""}>Stop</button>`
    : `<button class="btn" data-act="worker-start" ${serverBusy ? "disabled" : ""} title="${serverBusy ? "Stop the server first" : ""}">Share as a worker</button>`;
  const fact = (label, value) => `<span>${label} <span class="mono selectable">${value}</span></span>`;
  let body;
  if (running) {
    const layers = st.layers ? `${span_of(st.layers)}${st.n_layers ? ` of ${st.n_layers}` : ""}` : "none yet";
    body = `<div class="facts">
        ${w.addr ? `<span>Heads add <span class="mono selectable">${esc(w.addr)}</span> <button class="btn icon ghost" data-act="worker-copy" title="Copy">${ICON.copy}</button></span>` : ""}
        ${fact("Layers held", esc(layers))}
        ${fact("Head", esc(st.head || "none"))}
        ${st.offer_gb ? fact("Offers", `${st.offer_gb.toFixed(1)} GB`) : ""}
        ${st.receiving ? fact("Received", `${st.receiving.done_gb.toFixed(1)} of ${st.receiving.total_gb.toFixed(1)} GB`) : w.cache_bytes ? fact("Received layers", gb(w.cache_bytes)) : ""}
        ${w.uptime_s != null ? fact("Up", dur(w.uptime_s)) : ""}
      </div>
      <div class="small muted">${w.announced ? "Announced on the network: heads list it with Find in Server settings, Mesh." : st.listening ? "Heads on this network reach it at the address above with the same mesh token." : "Starting the worker..."}${st.model ? ` Checkpoint <span class="mono">${esc(st.model)}</span>; a head with another one sends its layers.` : " No checkpoint here: a head sends the layers it assigns, and they are kept for the next time."}</div>
      ${st.refused ? `<div class="small" style="color:var(--signal-warn)">Turned away ${esc(st.refused)}</div>` : ""}`;
  } else {
    const cache = w.cache_bytes
      ? `<div class="row small"><span class="muted">Layers received from heads: <span class="mono">${gb(w.cache_bytes)}</span></span><span class="spacer"></span><button class="btn ghost danger" data-act="worker-forget">Forget</button></div>`
      : "";
    body = `<div class="small muted">Lends this computer to a head on another one: it holds a span of the model's layers and runs them for every token. Needs the head's mesh token; without a copy of the head's checkpoint here the head sends the layers it assigns, and they are kept for the next time. Heads find it with Find in Server settings, Mesh.</div>
      ${cache}
      ${showBlocked ? blocked.map((i) => `<div class="small" style="color:var(--signal-err)">${esc(i.message)}</div>`).join("") : ""}
      ${showBlocked ? `<div class="row"><button class="btn ghost" data-act="settings">Open Server settings, Mesh</button></div>` : ""}
      ${w.phase === "failed" && w.detail ? `<div class="small" style="color:var(--signal-err)">${esc(w.detail)}</div>` : ""}
      <pre class="cmd selectable">${esc(w.command)}</pre>`;
  }
  const errLine = st.error ? `<div class="small" style="color:var(--signal-err)">${esc(st.error)}</div>` : "";
  const tail = w.log.filter((l) => !l.text.startsWith("$ ")).slice(-3);
  const log = (running || w.phase === "failed") && tail.length ? `<pre class="cmd tail selectable">${esc(tail.map((l) => l.text).join("\n"))}</pre>` : "";
  return `<div class="card stack worker" data-key="worker-${running ? "on" : "off"}">
    <div class="row"><h3>Mesh worker</h3>${chip}<span class="spacer"></span>${button}</div>
    ${body}${errLine}${log}</div>`;
}
/* The engine's crash bundle: what panicked, and the file to hand to a bug
   report. It holds no prompt or reply text. */
function crashCard(c) {
  if (!c) return "";
  const when = c.at ? new Date(c.at * 1000).toLocaleString() : "";
  return `<div class="card stack">
    <div class="row"><h3>The engine crashed</h3><span class="spacer"></span>
      <button class="btn" data-act="crash-reveal" data-path="${esc(c.path || "")}" ${c.path ? "" : "disabled"}>Show the crash bundle</button></div>
    <div class="small selectable" style="color:var(--signal-err)">${esc(c.panic)}</div>
    <div class="small muted selectable">${esc(c.version)} · ${esc(c.backend)} · ${esc(c.model_id)}${when ? ` · ${esc(when)}` : ""}</div>
    ${c.log && c.log.length ? `<pre class="cmd tail selectable">${esc(c.log.join("\n"))}</pre>` : ""}
    <div class="small muted">The bundle has no prompt or reply text.</div>
  </div>`;
}

const serverPage = {
  el: $("#page-server"),
  loaded: false,
  loading: false,
  show() {
    if (this.loaded) invoke("profile_get").then((p) => { S.profileView = p; this.tick(); }).catch(() => {});
    this.tick();
  },
  /* The first paint waits for everything that adds a card or a line to this
     page, so nothing pops in and pushes the rest down a second later. */
  async preload() {
    if (this.loading) return;
    this.loading = true;
    const remote = !!S.snap.remote;
    const [profile, clients, history, bench] = await Promise.allSettled([
      invoke("profile_get"),
      remote ? [] : invoke("clients_get"),
      invoke("history_get"),
      invoke("bench_history"),
    ]);
    if (profile.status === "fulfilled") S.profileView = profile.value;
    S.clients = clients.status === "fulfilled" ? clients.value : remote ? undefined : [];
    if (history.status === "fulfilled") S.history = history.value;
    if (bench.status === "fulfilled") S.bench = bench.value;
    this.clientsAt = this.histAt = Date.now();
    this.loaded = true;
    this.loading = false;
    this.tick();
  },
  tick() {
    const s = S.snap;
    if (!s) return;
    if (!this.loaded) { this.preload(); return; }
    const v = s.server;
    const m = v.metrics || {};
    const running = ["ready", "starting", "stopping"].includes(v.phase);
    // Behind the front door clients use its address, not the server's own port.
    const url = s.on_demand && s.client_url ? `${s.client_url}/v1` : v.base_url ? `${v.base_url}/v1` : "";
    let title, sub;
    switch (v.phase) {
      case "ready":
        title = esc(v.model_id);
        sub = `Serving at <span class="mono selectable">${esc(url)}</span>${v.uptime_s != null ? ` - up ${dur(v.uptime_s)}` : ""}${v.load_s ? `, loaded in ${v.load_s.toFixed(1)} s` : ""}`;
        if (s.idle_left_s != null) sub += `<br>Stops after idle time in ${dur(s.idle_left_s)} unless a request comes.`;
        break;
      case "starting":
        title = "Loading the model";
        sub = "The server answers once the weights are in memory. A 32 GB checkpoint takes about 10 s from a fast SSD.";
        break;
      case "stopping":
        title = "Stopping";
        sub = "Writing prefix snapshots and releasing memory.";
        break;
      case "failed":
        title = "The server stopped with an error";
        sub = `${esc(v.detail)}. <a data-act="logs">Open the log</a>.`;
        break;
      case "external":
        title = "A server is already running";
        sub = `Something answers at <span class="mono selectable">${esc(url)}</span> that this app did not start. Agents can use it as is.`;
        break;
      default:
        if (s.on_demand && v.phase === "stopped") {
          title = "Starts on the first request";
          sub = `Listening at <span class="mono selectable">${esc(url)}</span>. A request that needs the model loads it; health checks and model lists do not.`;
          break;
        }
        title = "The server is stopped";
        sub = S.profileView
          ? `Profile <b>${esc(s.profile)}</b> serves <span class="mono selectable">${esc(S.profileView.checkpoint)}</span>${S.profileView.plan ? `<br><span class="small muted">${esc(S.profileView.plan.summary)}</span>` : ""}`
          : "";
    }
    const workerOn = s.worker && ["starting", "ready", "stopping"].includes(s.worker.phase);
    if (workerOn && !running) sub += `${sub ? "<br>" : ""}This computer is shared as a mesh worker; stop the worker to serve here.`;
    const canStart = !s.remote && v.phase !== "external" && !workerOn;
    const buttons = running && v.owned
      ? `<button class="btn big" data-act="stop" ${v.phase === "stopping" ? "disabled" : ""}>Stop</button>
         <button class="btn big" data-act="restart" ${v.phase !== "ready" ? "disabled" : ""}>Restart</button>`
      : `<button class="btn primary big" data-act="start" ${canStart ? "" : "disabled"}>${ICON.play} Start server</button>`;
    const itl = m.tachyon_itl_ms;
    const live = v.phase === "ready" || v.phase === "external";
    const pct = (x) => (x == null ? "-" : `${Math.round(x * 100)}`);
    const sys = s.system;
    const usedPct = sys.mem_total ? ((sys.mem_total - sys.mem_available) * 100) / sys.mem_total : 0;
    const rssPct = sys.server_rss && sys.mem_total ? Math.min(usedPct, (sys.server_rss * 100) / sys.mem_total) : 0;
    const smoke = S.smoke;
    if (s.share_url) sub += `<br>Shared on the network at <span class="mono selectable">${esc(s.share_url)}</span>.`;
    const growth = s.swap_growth || 0;
    const guardChip = s.guard === "critical" ? `<span class="chip err">Swap +${gb(growth)}/min</span>` : s.guard === "warn" ? `<span class="chip warn">Swap +${gb(growth)}/min</span>` : "";
    // Nice mode: 0 normal, 1 ease, 2 shed, 3 hold (tachyon_nice_level).
    const NICE = [["ok", "Nice: normal", "Nice mode is on and nothing asks it to back off."],
      ["warn", "Nice: easing", "Pausing between steps so other apps get GPU and CPU time."],
      ["warn", "Nice: shedding", "Dropping caches so other apps get memory."],
      ["err", "Nice: holding", "Waiting until memory frees up; requests are delayed."]];
    const nl = live ? m.tachyon_nice_level : undefined;
    const nice = nl != null && NICE[nl] ? `<span class="chip ${NICE[nl][0]}" title="${esc(NICE[nl][2] + (v.nice_reasons ? ` Why: ${v.nice_reasons}.` : ""))}">${NICE[nl][1]}</span>` : "";
    if (!s.remote && Date.now() - (this.clientsAt || 0) > 3000) {
      this.clientsAt = Date.now();
      invoke("clients_get").then((c) => { S.clients = c; }).catch(() => {});
    }
    if (Date.now() - (this.histAt || 0) > 10000) {
      this.histAt = Date.now();
      invoke("history_get").then((h) => { S.history = h; }).catch(() => {});
      if (!S.bench) invoke("bench_history").then((b) => { S.bench = b; this.tick(); }).catch(() => {});
    }
    morph(this.el, `
      <div class="card hero">
        <div>
          <div class="hero-title">${title}</div>
          <div class="hero-sub">${sub}</div>
        </div>
        <div class="row">${buttons}
          ${url ? `<button class="btn icon big" data-act="copy-url" title="Copy API address">${ICON.copy}</button>` : ""}
        </div>
      </div>
      ${crashCard(v.crash)}
      ${workerOn ? workerCard(s) : ""}
      <div class="metrics">
        ${metric("Decode", live && itl > 0 ? (1000 / itl).toFixed(1) : "-", "tok/s", !live)}
        ${metric("First token", live && m.tachyon_ttft_ms ? Math.round(m.tachyon_ttft_ms) : "-", "ms", !live)}
        ${metric("Prefix hits", live ? pct(m.tachyon_prefix_hit_ratio) : "-", "%", !live)}
        ${metric("KV cache", live ? pct(m.tachyon_kv_occupancy_ratio) : "-", "%", !live)}
        ${metric("Queue", live && m.tachyon_queue_depth != null ? m.tachyon_queue_depth : "-", "req", !live)}
        ${metric("Server RAM", !sys.server_rss ? "-" : sys.server_rss >= 1e9 ? (sys.server_rss / 1e9).toFixed(1) : Math.round(sys.server_rss / 1e6), !sys.server_rss || sys.server_rss >= 1e9 ? "GB" : "MB", !sys.server_rss)}
      </div>
      <div class="grid2">
        <div class="card stack">
          <div class="row"><h3>Memory</h3>${guardChip}${nice}<span class="spacer"></span><span class="small muted mono">${gb(sys.mem_total - sys.mem_available)} of ${gb(sys.mem_total)} used</span></div>
          <div class="meter"><span class="model" style="width:${rssPct.toFixed(1)}%"></span><span class="used" style="width:${Math.max(0, usedPct - rssPct).toFixed(1)}%"></span></div>
          ${spark(S.history, sys.mem_total)}
          <div class="small muted">${sys.swap_used > 1e9 ? `Swap in use: <span class="mono">${gb(sys.swap_used)}</span>. Heavy swapping slows decoding${sys.engine_supported ? "; a memory budget avoids it" : ""}.` : "No heavy swapping."}${sys.server_mapped >= 1e8 ? ` The server also maps <span class="mono">${gb(sys.server_mapped)}</span> of the checkpoint: page cache the system takes back when other apps need memory.` : ""}${s.lock_present ? " The model lock is held by another process." : ""}</div>
        </div>
        <div class="card stack">
          <div class="row"><h3>Test prompt</h3><span class="spacer"></span>
            <button class="btn" data-act="smoke" ${live ? "" : "disabled"}>Send</button></div>
          <div class="small ${smoke?.error ? "" : "muted"} selectable" style="${smoke?.error ? "color:var(--signal-err)" : ""}">
            ${smoke ? (smoke.pending ? "Waiting for the reply..." : smoke.error ? esc(smoke.error) : `"${esc(smoke.text)}" <span class="mono">${smoke.ms} ms${smoke.tokens ? `, ${smoke.tokens} tokens` : ""}</span>`) : "Sends one short chat request and shows the reply and latency."}
          </div>
        </div>
      </div>
      ${workerOn ? "" : workerCard(s)}
      ${clientsCard()}
      ${benchCard(live)}
      ${S.profileView && !s.remote ? `<div class="card stack">
        <div class="row"><h3>Command</h3><span class="spacer"></span>
          <button class="btn ghost" data-act="copy-cmd">${ICON.copy} Copy</button>
          <button class="btn ghost" data-act="settings">Edit server settings</button></div>
        <pre class="cmd selectable">${esc(S.profileView.command)}</pre></div>` : ""}
    `);
  },
};
/* Clients: usage by the token or app a request comes from, tokens for the
   network share, and pinned prefixes. */
function clientsCard() {
  const list = S.clients;
  if (S.snap?.remote || !list) return "";
  const num = (x) => (x == null ? "-" : x >= 1e6 ? `${(x / 1e6).toFixed(1)}M` : x >= 1e4 ? `${Math.round(x / 1e3)}k` : String(Math.round(x)));
  const ago = (t) => { if (!t) return "-"; const d = Math.max(0, Math.round(Date.now() / 1000 - t)); return d < 60 ? "now" : `${dur(d)} ago`; };
  const rows = list.map((c) => {
    const st = c.stats || {};
    const hit = st.prompt_tokens ? `${Math.round((st.cached_tokens * 100) / st.prompt_tokens)}%` : "-";
    const pin = c.pinned
      ? `<button class="btn ghost" data-act="client-pin" data-name="${esc(c.name)}" data-on="0" title="Stop loading this prompt after a start">Pinned</button>`
      : `<button class="btn ghost" data-act="client-pin" data-name="${esc(c.name)}" data-on="1" ${c.can_pin ? "" : "disabled"} title="${c.can_pin ? "Load this client's last prompt into the prefix cache after every start" : "No request from it through Tachyon yet"}">Pin</button>`;
    const tok = c.token
      ? `<button class="btn icon ghost" data-act="client-copy" data-name="${esc(c.name)}" title="Copy its token">${ICON.copy}</button><button class="btn ghost danger" data-act="client-remove" data-name="${esc(c.name)}">Remove</button>`
      : "";
    return `<tr data-key="${esc(c.name)}"><td><div class="board-name">${esc(c.name)}${c.token ? `<span class="chip">token</span>` : ""}</div></td>
      <td class="num mono">${num(st.requests)}${st.failed ? ` <span class="faint">(${num(st.failed)} failed)</span>` : ""}</td>
      <td class="num mono">${num(st.prompt_tokens)}</td><td class="num mono">${hit}</td><td class="num mono">${num(st.output_tokens)}</td>
      <td class="num mono">${st.ttft_ms ? `${Math.round(st.ttft_ms)} ms` : "-"}</td><td class="small muted">${ago(c.last_used)}</td>
      <td><div class="row">${pin}${tok}</div></td></tr>`;
  }).join("");
  return `<div class="card stack">
    <div class="row"><h3>Clients</h3><span class="spacer"></span>
      <input id="client-name" placeholder="name, for example laptop" style="width:200px" spellcheck="false" autocomplete="off">
      <button class="btn" data-act="client-add">Add client</button></div>
    <div class="small muted">Requests count under the token they carry, else under the app that sends them. A client's token lets it in through Share on the network. Pin loads a client's last prompt into the prefix cache after every start, so its first request is fast.</div>
    ${list.length ? `<div class="board-scroll"><table class="board"><thead><tr><th>Client</th><th class="num">Requests</th><th class="num">Prompt tokens</th><th class="num">Cached</th><th class="num">Output</th><th class="num">First token</th><th>Last</th><th></th></tr></thead><tbody>${rows}</tbody></table></div>`
      : `<div class="small muted">No requests yet.</div>`}
  </div>`;
}

serverPage.el.addEventListener("click", async (e) => {
  const b = e.target.closest("[data-act]");
  if (!b || b.disabled) return;
  const v = S.snap?.server;
  const name = b.dataset.name;
  const refreshClients = async () => { try { S.clients = await invoke("clients_get"); } catch {} serverPage.tick(); };
  switch (b.dataset.act) {
    case "client-add": {
      const input = $("#client-name");
      const made = await run(() => invoke("client_add", { name: input.value }));
      if (made) { input.value = ""; await copy(made.token); toast(`Made a token for ${made.name} and copied it.`); }
      return refreshClients();
    }
    case "client-copy": return copy((S.clients || []).find((c) => c.name === name)?.token || "");
    case "client-remove":
      if (!(await ask({ title: `Remove ${name}?`, body: "Its token stops working at once.", ok: "Remove", danger: true }))) return;
      await run(() => invoke("client_remove", { name }));
      return refreshClients();
    case "client-pin":
      await run(() => invoke("client_pin", { name, on: b.dataset.on === "1" }), b.dataset.on === "1" ? `Pinned ${name}: its prompt loads after every start.` : undefined);
      return refreshClients();
    case "start": return startServer(false);
    case "stop": return run(() => invoke("server_stop"));
    case "restart": return run(() => invoke("server_restart"));
    case "copy-url": return copy(url_of(S.snap));
    case "crash-reveal": return run(() => invoke("reveal", { path: b.dataset.path }));
    case "copy-cmd": return copy(S.profileView.command);
    case "logs": return go("logs");
    case "settings": return go("settings");
    case "worker-start": {
      if (S.snap?.worker?.issues.some((i) => i.error)) { S.workerTried = true; return serverPage.tick(); }
      await run(() => invoke("worker_start"), "Sharing this computer as a mesh worker."); return tick();
    }
    case "worker-stop": await run(() => invoke("worker_stop")); return tick();
    case "worker-forget": {
      const ok = await ask({ title: "Forget received layers?", body: `Deletes the layers heads sent this computer (${gb(S.snap?.worker?.cache_bytes || 0)}). A head sends them again the next time it needs them.`, ok: "Forget", danger: true });
      if (ok) await run(() => invoke("worker_forget"), "Received layers deleted.");
      return tick();
    }
    case "worker-copy": return copy(S.snap.worker.addr || "");
    case "bench": return runBench();
    case "smoke":
      S.smoke = { pending: true };
      serverPage.tick();
      try { S.smoke = await invoke("smoke_test"); } catch (err) { S.smoke = { error: errText(err) }; }
      serverPage.tick();
  }
});

/* ---------- models page ---------- */
const modelsPage = {
  el: $("#page-models"),
  list: null,
  timer: 0,
  tab: "mine",
  show() {
    if (!this.list) {
      this.el.innerHTML = `<div class="seg" id="models-tabs"><button data-act="tab" data-tab="mine" class="on">My models</button><button data-act="tab" data-tab="best">Best open models</button></div>
        <div id="tab-best" class="tabbody" hidden></div>
        <div id="tab-mine" class="tabbody">
        <div id="model-list" class="stack"></div>
        <div id="found-list" class="stack"></div>
        <div class="card stack">
          <div class="row"><h3>Find a model on Hugging Face</h3><span class="spacer"></span><span class="small muted">Check a checkpoint against your active backend. Single-machine MLX also supports ZAYA.</span></div>
          <form class="add-model" id="hub-form">
            <input type="text" name="q" placeholder="Search, or paste org/model-name" autocomplete="off" spellcheck="false">
            <select name="kind"><option value="auto">Detect kind</option><option value="checkpoint">Checkpoint</option><option value="dflash">DFlash draft</option><option value="other">Other</option></select>
            <button class="btn primary">Search</button>
          </form>
          <div id="hub-results" class="stack"></div>
        </div>
        <div class="card stack" id="storage"></div>
        </div>`;
      this.list = $("#model-list", this.el);
      $("#hub-form").addEventListener("submit", (e) => { e.preventDefault(); this.search(e.target.q.value.trim()); });
    }
    if (this.tab === "best") return this.board.show();
    this.refresh();
    this.storage();
    this.found();
  },
  /** Checkpoints other apps downloaded that tachyon serves. */
  async found() {
    let list = [];
    try { list = await invoke("caches_scan"); } catch { return; }
    morph($("#found-list"), list.length ? `<div class="card stack">
      <div class="row"><h3>Found on this computer</h3><span class="spacer"></span><span class="small muted">In the Hugging Face cache and LM Studio; used where they are, not copied.</span></div>
      ${list.map((f) => `<div class="row" data-key="${esc(f.path)}"><b>${esc(f.repo)}</b><span class="chip">${esc(f.source)}</span>${f.complete ? "" : `<span class="chip warn">Incomplete</span>`}
        ${f.bytes ? `<span class="mono small">${gb(f.bytes)}</span>` : ""}<span class="mono faint small selectable" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;min-width:0;flex:1">${esc(f.path)}</span>
        <button class="btn primary" data-act="adopt-found" data-repo="${esc(f.repo)}" data-path="${esc(f.path)}" ${f.complete ? "" : "disabled"}>Add</button></div>`).join("")}
    </div>` : "");
  },
  setTab(tab) {
    this.tab = tab;
    $$("#models-tabs button").forEach((b) => b.classList.toggle("on", b.dataset.tab === tab));
    $("#tab-mine").hidden = tab !== "mine";
    $("#tab-best").hidden = tab !== "best";
    this.show();
  },
  /** Finds MLX quants of a model from the leaderboard. */
  findMlx(query) {
    this.setTab("mine");
    const f = $("#hub-form");
    f.q.value = query;
    f.kind.value = "auto";
    f.scrollIntoView({ block: "center" });
    this.search(query);
  },
  async storage() {
    let st;
    try { st = await invoke("storage_get"); } catch { return; }
    const row = (name, bytes, extra = "") => `<div class="row small"><span>${esc(name)}</span><span class="spacer"></span><span class="mono">${bytes ? gb(bytes) : "-"}</span>${extra}</div>`;
    const pinNames = (st.pins || []).map((p) => p.name);
    const pinsLabel = pinNames.length ? `Pinned prompts: ${pinNames.slice(0, 6).join(", ")}${pinNames.length > 6 ? ` and ${pinNames.length - 6} more` : ""}${st.pins_private ? "; readable only by you" : ""}` : "Pinned prompts: none";
    morph($("#storage"), `
      <div class="row"><h3>Storage</h3>${st.low ? `<span class="chip warn">Disk nearly full</span>` : ""}<span class="spacer"></span>
        <span class="small muted">${st.models_free != null ? `${gb(st.models_free)} free on the models disk` : ""}</span></div>
      ${st.models.map((m) => row(m.name, m.bytes)).join("") || `<div class="small faint">No models on disk.</div>`}
      <div class="storage-sep"></div>
      ${row(`${st.prefix.name}: saved prompt prefixes that make repeat requests start fast`, st.prefix.bytes, `<button class="btn ghost" data-act="prefix-clear" ${st.prefix.bytes && ["stopped", "failed"].includes(S.snap?.server.phase) ? "" : "disabled"} title="${["stopped", "failed"].includes(S.snap?.server.phase) ? "" : "Stop the server first: it reads and writes them while it runs."}">Clear</button><button class="btn icon ghost" data-act="reveal-path" data-path="${esc(st.prefix.path)}" title="Show in file manager">${ICON.folder}</button>`)}
      ${row(pinsLabel, st.pins_total, `<button class="btn ghost" data-act="pins-clear" ${st.pins_total ? "" : "disabled"} title="Delete every pinned prompt">Clear</button><button class="btn icon ghost" data-act="reveal-path" data-path="${esc(st.pins_dir)}" title="Show in file manager">${ICON.folder}</button>`)}
      ${row(st.app.name, st.app.bytes, `<button class="btn icon ghost" data-act="reveal-path" data-path="${esc(st.app.path)}" title="Show in file manager">${ICON.folder}</button>`)}`);
  },
  async search(q) {
    const box = $("#hub-results");
    const kind = $("#hub-form").kind.value;
    const exact = /^[\w.-]+\/[\w.-]+$/.test(q);
    box.innerHTML = `<div class="small muted">Searching...</div>`;
    let found = [];
    try { found = await invoke("hub_search", { query: q }); } catch (e) { box.replaceChildren(errorText(errText(e))); return; }
    if (exact && !found.some((f) => f.id === q)) found.unshift({ id: q, downloads: null });
    this.results = found.map((f) => ({ ...f, kind }));
    this.renderResults();
    this.results.slice(0, 8).forEach((r) => this.probe(r));
  },
  async probe(r) {
    r.probing = true;
    this.renderResults();
    try { Object.assign(r, await invoke("hub_probe", { repo: r.id }), { probed: true }); } catch (e) { r.error = errText(e); }
    r.probing = false;
    this.renderResults();
  },
  renderResults() {
    const quant = (r) => !r.supported || r.bits == null ? ""
      : r.bits === 4 && (r.group_size ?? 64) === 64 ? `<span class="chip">4-bit</span>`
      : `<span class="chip warn" title="Runs on the general MLX path, without tachyon's 4-bit kernels; decode is slower.">${r.bits}-bit, slower</span>`;
    const FIT = { fits: ["ok", "Fits in memory"], budget: ["warn", S.snap?.system.engine_supported ? "Needs a memory budget" : "Reads from disk"], too_big: ["err", "Too big for this computer"] };
    morph($("#hub-results"), (this.results || []).map((r, i) => {
      const fit = r.probed && FIT[r.fit];
      const chips = r.probing ? `<span class="chip">Checking...</span>`
        : r.error ? `<span class="chip err">${esc(r.error)}</span>`
        : r.probed ? `${r.bytes ? `<span class="chip">${gb(r.bytes)}</span>` : ""}${fit && r.bytes ? `<span class="chip ${fit[0]}">${fit[1]}</span>` : ""}${quant(r)}${r.supported ? `<span class="chip ok">Supported</span>` : `<span class="chip warn">${r.architectures?.length ? esc(r.architectures[0]) : "Unknown architecture"}</span>`}`
        : `<button class="btn ghost" data-act="hub-probe" data-i="${i}">Check fit</button>`;
      return `<div class="hub-row" data-key="${esc(r.id)}">
        <a data-act="hub-open" data-i="${i}" class="mono">${esc(r.id)}</a>
        <span class="small faint">${r.downloads != null ? `${Number(r.downloads).toLocaleString()} downloads` : ""}</span>
        <span class="row">${chips}</span>
        <button class="btn ${r.added ? "ghost" : "primary"}" data-act="hub-add" data-i="${i}" ${r.added ? "disabled" : ""}>${r.added ? "Added" : "Add"}</button>
      </div>`;
    }).join("") || `<div class="small faint">Nothing found.</div>`);
  },
  tick() {
    if (this.tab === "mine" && Date.now() - this.timer > 1500) this.refresh();
    else if (this.tab === "best") this.board.poll();
  },
  async refresh() {
    this.timer = Date.now();
    try { S.models = await invoke("models"); } catch (e) { return; }
    this.render();
  },
  render() {
    const rows = (S.models || []).map((m) => {
      const d = m.download;
      const active = d && (d.phase === "downloading" || d.phase === "listing");
      const status = active ? `<span class="chip accent">Downloading</span>`
        : m.status === "ready" ? `<span class="chip ok">On disk</span>`
        : m.status === "partial" ? `<span class="chip warn">Incomplete</span>`
        : `<span class="chip">Not downloaded</span>`;
      const kind = m.kind === "dflash" ? "Draft model" : m.kind === "checkpoint" ? "Checkpoint" : "Other";
      const useLabel = m.kind === "dflash" ? (m.in_use ? "Stop using" : "Use as draft") : "Serve this";
      let primary = "";
      if (active) primary = `<button class="btn" data-act="cancel">Cancel</button>`;
      else if (m.status === "missing") primary = `<button class="btn primary" data-act="download">Download</button>`;
      else if (m.status === "partial") primary = `<button class="btn primary" data-act="download">Resume</button>`;
      else if (m.supported && m.kind !== "other" && (!m.in_use || m.kind === "dflash")) primary = `<button class="btn ${m.in_use ? "" : "primary"}" data-act="use">${useLabel}</button>`;
      else if (m.in_use) primary = `<button class="btn" disabled title="The active profile serves this model">Active</button>`;
      const size = d && d.total ? d.total : m.size_gb * 1e9;
      const progress = d && d.total > 0 && (active || d.phase === "failed" || d.phase === "cancelled") ? `
        <div class="progress">
          <div class="meter"><span style="width:${((d.done * 100) / d.total).toFixed(2)}%"></span></div>
          <div class="row small muted">
            <span class="mono">${gb(d.done)} / ${gb(d.total)}</span>
            ${active && d.bps > 0 ? `<span class="mono">${bytes(d.bps)}/s</span>` : ""}
            ${active && d.eta_s != null ? `<span>${dur(d.eta_s)} left</span>` : ""}
            <span class="mono">${d.files_done}/${d.files_total} files</span>
            <span class="spacer"></span>
            <span class="mono faint">${esc(d.current)}</span>
          </div>
        </div>` : active ? `<div class="progress small muted">Listing files...</div>` : "";
      const err = d && d.phase === "failed" ? `<div class="progress small selectable" style="color:var(--signal-err)">${esc(d.error)} <a data-act="dismiss">Dismiss</a></div>` : "";
      return `<div class="card model" data-key="${esc(m.id)}" data-id="${esc(m.id)}">
        <div class="stack">
          <div class="title"><h3>${esc(m.name)}</h3>${status}<span class="chip">${kind}</span>
            ${m.in_use ? `<span class="chip accent">In use</span>` : ""}
            ${m.supported || m.status === "missing" ? "" : `<span class="chip warn">Unsupported architecture</span>`}</div>
          ${m.description ? `<div class="muted">${esc(m.description)}</div>` : ""}
          <div class="facts">
            <a data-act="hf">${esc(m.repo)}</a>
            ${size ? `<span class="mono">${gb(size)}</span>` : ""}
            ${m.on_disk && m.status !== "missing" ? `<span>on disk <span class="mono">${gb(m.on_disk)}</span></span>` : ""}
            <span class="mono faint selectable">${esc(m.path)}</span>
          </div>
          ${(m.found || []).map((f) => `<div class="row small"><span class="chip ${f.complete ? "ok" : "warn"}">${f.complete ? "Found" : "Found, incomplete"}</span><span class="muted">in the ${esc(f.source)}</span>
            <span class="mono faint selectable" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;min-width:0">${esc(f.path)}</span>
            ${f.complete ? `<button class="btn ghost" data-act="adopt" data-path="${esc(f.path)}" title="Use this folder as it is; nothing is copied">Use this copy</button>` : ""}</div>`).join("")}
        </div>
        <div class="actions">${primary}
          ${m.status !== "missing" ? `<button class="btn icon ghost" data-act="reveal" title="Show in file manager">${ICON.folder}</button>` : ""}
          <button class="btn ghost" data-act="locate" title="Use a folder you already have">Locate</button>
          ${m.status !== "missing" && !active ? `<button class="btn ghost danger" data-act="delete">Delete</button>` : ""}
          ${!m.builtin ? `<button class="btn ghost" data-act="forget">Remove</button>` : ""}
        </div>
        ${progress}${err}
      </div>`;
    });
    morph(this.list, rows.join("") || `<div class="empty"><b>No models yet</b>Search Hugging Face below, or locate a folder you already have.</div>`);
  },
};
/* Best open models: public benchmark results per open-weight model. */
const BOARD_GROUPS = {
  all: { label: "Overview", keys: ["aa_intelligence", "arena_text", "gpqa_diamond", "swe_bench_verified"] },
  coding: { label: "Coding", keys: ["aa_coding", "swe_bench_verified", "aider_polyglot", "webdev_arena"] },
  agentic: { label: "Agents", keys: ["aa_agentic", "terminal_bench"] },
  reasoning: { label: "Reasoning", keys: ["aa_intelligence", "gpqa_diamond", "hle", "aime", "math_level_5", "livebench"] },
  chat: { label: "Chat", keys: ["arena_text"] },
};
/* What a model does on this computer, from the Rust verdict: the badge, and
   which states the "Runs on this computer" filter keeps. */
const BOARD_VERDICT = {
  runs: ["ok", "Runs here"],
  runs_ssd: ["warn", "Experts from SSD"],
  mesh: ["warn", "With mesh"],
  mesh_possible: ["warn", "Mesh possible"],
  cpu: ["ok", "cpu backend"],
  cpu_slow: ["warn", "cpu, from disk"],
  too_big: ["", "Too big"],
  unsupported: ["", "Not supported"],
  no_weights: ["", "No MLX weights"],
  unknown: ["", "Size unknown"],
};
const BOARD_RUNS = new Set(["runs", "runs_ssd", "mesh", "cpu"]);
const BOARD_FAMILY = { qwen4: "Qwen4", qwen35: "Qwen3.5", zaya: "ZAYA" };
const boardB = (b) => b >= 1000 ? `${+(b / 1000).toFixed(1)}T` : `${+b.toFixed(1)}B`;
modelsPage.board = {
  data: null,
  loading: false,
  error: "",
  group: "all",
  sort: "",
  runs: true,
  repo: false,
  q: "",
  limit: 50,
  // Lookups of 4-bit builds by repo: "wait", "load" or { error }; the rest wait in `queue`.
  quants: {},
  queue: [],
  busy: 0,
  polled: 0,
  hot: 0,
  roadmapOpen: false,
  roadmapAll: false,
  async show(refresh = false) {
    const box = $("#tab-best");
    if (!box.firstChild) {
      box.innerHTML = `<div class="card stack">
          <div class="row"><h3>Best open models</h3><span class="spacer"></span><span class="small muted" id="board-at"></span><button class="btn ghost" data-act="board-refresh">Refresh</button></div>
          <div class="small muted">Open-weight models ranked by public benchmark results. Sources test different setups, so compare within a column, not across columns. A score is the best a model reached over its effort settings. Runs here says what tachyon does with the model on this computer; hover the badge for the numbers.</div>
          <form class="row wrap board-filters" id="board-filters">
            <div class="seg" id="board-groups">${Object.entries(BOARD_GROUPS).map(([k, g]) => `<button type="button" data-act="board-group" data-g="${k}" class="${k === this.group ? "on" : ""}">${g.label}</button>`).join("")}</div>
            <label class="check"><input type="checkbox" name="runs" ${this.runs ? "checked" : ""}> Runs on this computer</label>
            <span class="small muted" id="board-count"></span>
            <label class="check"><input type="checkbox" name="repo"> Weights on Hugging Face</label>
            <span class="spacer"></span>
            <input type="search" name="q" placeholder="Filter by name" autocomplete="off" spellcheck="false">
          </form>
          <div class="small muted" id="board-machine"></div>
          <div id="board-table"></div>
          <div id="board-roadmap"></div>
        </div>
        <div class="small faint" id="board-sources"></div>`;
      $("#board-filters").addEventListener("input", (e) => {
        const f = e.currentTarget;
        Object.assign(this, { runs: f.runs.checked, repo: f.repo.checked, q: f.q.value.trim().toLowerCase(), limit: 50 });
        this.render();
      });
      $("#board-filters").addEventListener("submit", (e) => e.preventDefault());
      // `toggle` does not bubble: the section's open state is kept across renders.
      $("#board-roadmap").addEventListener("toggle", (e) => { this.roadmapOpen = e.target.open; }, true);
    }
    if (!S.models) modelsPage.refresh();
    if (this.loading || (this.data && !refresh)) return this.render();
    this.loading = true;
    this.render();
    try { this.data = await invoke("board_get", { refresh }); this.error = ""; } catch (e) { this.error = errText(e); }
    this.loading = false;
    this.render();
  },
  /** Rows of the group that match the text and repo filters (`pool`), and of those the ones the Runs filter keeps. */
  rows() {
    const keys = BOARD_GROUPS[this.group].keys;
    const sort = keys.includes(this.sort) ? this.sort : keys[0];
    const pool = (this.data?.models || []).filter((m) =>
      keys.some((k) => m.scores[k] != null)
      && (!this.repo || (m.hf && m.weights?.public !== false))
      && (!this.q || `${m.name} ${m.hf || ""} ${m.org}`.toLowerCase().includes(this.q)));
    const rows = pool.filter((m) => !this.runs || BOARD_RUNS.has(m.verdict.state));
    // Sorted by the chosen column; rows without it follow, by how many of the
    // group's columns they have.
    rows.sort((a, b) => {
      const x = a.scores[sort], y = b.scores[sort];
      if (x != null || y != null) return x == null ? 1 : y == null ? -1 : y - x;
      return keys.filter((k) => b.scores[k] != null).length - keys.filter((k) => a.scores[k] != null).length;
    });
    return { keys, sort, rows, pool };
  },
  /** The size line of the model cell: what Hugging Face counts, else the name's guess, so it is never empty. */
  size(m) {
    const total = m.weights?.params ? `${boardB(m.weights.params / 1e9)} total` : m.params_b != null ? `${boardB(m.params_b)} from the name` : "Size unknown";
    return m.active_b ? `${total} · A${boardB(m.active_b)} active` : total;
  },
  /** The tooltip of the badge: the numbers behind the state. */
  tip(m) {
    const v = m.verdict, g = m.weights?.gguf4;
    return [
      v.tip,
      v.quants_pending && "The size is an estimate from the parameter count; the 4-bit weights are being looked up.",
      v.speed && `Speed: ${v.speed}.`,
      v.disk === false && `The download needs ${v.disk_need_gb.toFixed(1)} GB free on the models disk, ${v.disk_free_gb.toFixed(1)} GB are free.`,
      v.phone_min_gb && `A phone needs about ${v.phone_min_gb} GB of RAM for a 4-bit GGUF of it${g ? ` (${g.file})` : ", if one exists"}.`,
      m.weights?.mlx4 && `4-bit weights: ${m.weights.mlx4.repo} (${gb(m.weights.mlx4.bytes)})`,
    ].filter(Boolean).join("\n");
  },
  render() {
    if (!$("#board-table")) return;
    const d = this.data;
    $("#board-at").textContent = this.loading ? "Updating..." : d ? `Updated ${dur(Math.max(60, Date.now() / 1000 - d.at))} ago` : "";
    if (!d) {
      $("#board-count").textContent = "";
      $("#board-machine").textContent = "";
      morph($("#board-table"), this.error ? `<div class="small" style="color:var(--signal-err)">${esc(this.error)}</div>` : `<div class="small muted">Loading benchmark results...</div>`);
      morph($("#board-roadmap"), "");
      return;
    }
    const metric = Object.fromEntries(d.metrics.map((m) => [m.key, m]));
    const { keys, sort, rows, pool } = this.rows();
    const mc = d.machine;
    $("#board-count").textContent = `${pool.filter((m) => BOARD_RUNS.has(m.verdict.state)).length} of ${pool.length} run here`;
    $("#board-machine").textContent = `This computer: ${(mc.mem_total / 1e9).toFixed(1)} GB of memory, ${mc.backend} backend${mc.disk_free != null ? `, ${(mc.disk_free / 1e9).toFixed(1)} GB free on the models disk` : ""}${mc.workers ? `, ${mc.workers} mesh worker${mc.workers > 1 ? "s" : ""}` : ""}.`;
    const fmt = (m, v) => v == null ? `<span class="faint">-</span>` : m.unit === "%" ? v.toFixed(1) : Math.round(v);
    const head = `<tr><th>Model</th><th class="board-verdict">Runs here</th>${keys.map((k) => `<th class="num"><a data-act="board-sort" data-k="${k}" class="${k === sort ? "on" : ""}" title="${esc(`${metric[k].label}: ${metric[k].source}`)}">${esc(metric[k].label)}${k === sort ? " ↓" : ""}</a></th>`).join("")}</tr>`;
    const shown = rows.slice(0, this.limit);
    const body = shown.map((m) => {
      const v = m.verdict;
      const [cls, label] = BOARD_VERDICT[v.state] || ["", v.state];
      const where = [m.hf || m.org, m.matched && "Repo found by searching the name on Hugging Face", m.license && `License: ${m.license}`].filter(Boolean).join("\n");
      const g = m.weights?.gguf4;
      const chips = [
        v.disk === false && `<span class="chip warn" title="${esc(`The download needs ${v.disk_need_gb.toFixed(1)} GB free on the models disk; ${v.disk_free_gb.toFixed(1)} GB are free.`)}">needs ${Math.ceil(v.disk_need_gb)} GB free</span>`,
        g ? `<a class="chip" data-act="board-gguf" data-k="${esc(m.key)}" title="${esc(`For the phone: ${g.repo}/${g.file}, ${gb(g.bytes)}. A phone needs about ${v.phone_min_gb ?? "?"} GB of RAM for it. Download it from the phone's Models page. Click to open it on Hugging Face.`)}">GGUF ${esc(g.quant)} · ${gb(g.bytes)}</a>`
          : v.phone_min_gb && `<span class="chip" title="A 4-bit GGUF needs about this much phone RAM, if one exists.">phone ≥ ${Math.ceil(v.phone_min_gb)} GB</span>`,
      ].filter(Boolean).join("");
      const action = this.action(m);
      return `<tr data-key="${esc(m.key)}">
        <td><div class="board-name">${m.hf ? `<a data-act="board-open" data-k="${esc(m.key)}">${esc(m.name)}</a>` : esc(m.name)}${v.family ? ` <span class="chip accent" title="tachyon serves this architecture (${esc(BOARD_FAMILY[v.family] || v.family)}).">${esc(BOARD_FAMILY[v.family] || v.family)}</span>` : ""}</div>
          <div class="small faint board-sub" title="${esc(where)}">${esc(this.size(m))}</div></td>
        <td class="board-verdict"><div class="board-verdict-box"><span class="chip ${cls}" title="${esc(this.tip(m))}">${esc(label)}</span>${v.resident_pct != null ? `<span class="small muted">${v.resident_pct}% in memory</span>` : v.size_gb != null ? `<span class="small muted">${v.quants_pending ? "~" : ""}${+v.size_gb.toFixed(1)} GB</span>` : ""}${action.html ?? `<button type="button" class="btn ghost board-find" data-act="board-find" data-k="${esc(m.key)}" title="Search Hugging Face for MLX weights of this model">MLX</button>`}</div>${chips ? `<div class="board-verdict-box">${chips}</div>` : ""}</td>
        ${keys.map((k) => `<td class="num mono${k === sort ? " on" : ""}">${fmt(metric[k], m.scores[k])}</td>`).join("")}
      </tr>`;
    }).join("");
    const count = (...states) => pool.filter((m) => states.includes(m.verdict.state)).length;
    const unsupported = count("unsupported"), unknown = count("unknown");
    const rest = pool.length - count(...BOARD_RUNS) - unsupported - unknown;
    morph($("#board-table"), rows.length
      ? `<div class="board-scroll"><table class="board board-models"><thead>${head}</thead><tbody>${body}</tbody></table></div>
         ${rows.length > this.limit ? `<div class="row"><button class="btn ghost" data-act="board-more">Show all ${rows.length}</button></div>` : ""}`
      : this.runs && pool.length
        ? `<div class="empty">${this.q ? `None of the models matching "${esc(this.q)}" runs here with tachyon.` : "No ranked model runs here with tachyon yet."} Of ${pool.length}: ${unsupported} use architectures tachyon does not serve, ${unknown} have no Hugging Face repo to check, ${rest} are too big or have no 4-bit MLX weights. <button type="button" class="btn ghost" data-act="board-showall">Show all</button></div>`
        : `<div class="small faint">No models match.</div>`);
    morph($("#board-roadmap"), this.roadmap(d, metric));
    morph($("#board-sources"), `Sources: ${d.sources.map((s) => `<a data-act="board-src" data-url="${esc(s.url)}">${esc(s.name)}</a> (${esc(s.license)}, ${s.rows} results${s.error ? `, <span style="color:var(--signal-warn)" title="${esc(s.error)}">last update failed</span>` : ""})`).join("; ")}. Sizes and architectures: Hugging Face.`);
    this.lookup(shown);
  },
  /** "Not supported yet": the models of architectures tachyon does not serve, grouped by architecture, the biggest group first. */
  roadmap(d, metric) {
    const groups = d.roadmap || [];
    if (!groups.length) return "";
    const total = groups.reduce((n, g) => n + g.count, 0);
    const shown = this.roadmapAll ? groups : groups.slice(0, 12);
    const score = (r) => { const m = metric[r.metric]; return `${esc(m?.label || r.metric)} ${m?.unit === "%" ? r.score.toFixed(1) : Math.round(r.score)}`; };
    const rows = shown.map((g) => {
      const [best, ...others] = g.models;
      const names = others.map((r) => r.name);
      return `<tr data-key="${esc(g.arch)}"><td class="mono">${esc(g.arch)}</td><td class="num">${g.count}</td>
        <td class="board-best">${esc(best.name)} <span class="faint">${score(best)}</span></td>
        <td class="small faint board-sub" title="${esc(names.join(", "))}">${names.length ? `${esc(names.slice(0, 3).join(", "))}${names.length > 3 ? ` and ${names.length - 3} more` : ""}` : ""}</td></tr>`;
    }).join("");
    return `<details class="board-roadmap" ${this.roadmapOpen ? "open" : ""}>
      <summary>Not supported yet <span class="chip">${total} models in ${groups.length} architectures</span></summary>
      <div class="small muted">Ranked models whose architecture no engine of this build serves, by architecture: a group with many models, or a high-ranked one, is what supporting that architecture would unlock first.</div>
      <div class="board-scroll"><table class="board"><thead><tr><th>Architecture</th><th class="num">Models</th><th>Best ranked</th><th>Others</th></tr></thead><tbody>${rows}</tbody></table></div>
      ${groups.length > shown.length ? `<div class="row"><button class="btn ghost" data-act="board-roadmap-all">Show all ${groups.length} architectures</button></div>` : ""}
    </details>`;
  },
  /** The Download action of a row, in My models' own terms: the 4-bit MLX repo found for it, and where that stands. `html` is null for a row without one. */
  action(m) {
    const v = m.verdict;
    if (!m.hf || !v.family) return {};
    const st = this.quants[m.hf];
    if (st === "wait" || st === "load") return { html: `<span class="small muted">Looking for 4-bit weights...</span>` };
    if (st?.error) return { html: `<span class="chip warn" title="${esc(st.error)}">Lookup failed</span><button type="button" class="btn ghost board-find" data-act="board-retry" data-repo="${esc(m.hf)}">Retry</button>` };
    const q = m.weights?.mlx4;
    if (!q || !["runs", "runs_ssd", "mesh", "mesh_possible", "cpu", "cpu_slow"].includes(v.state)) return {};
    const mine = S.models?.find((x) => x.repo === q.repo);
    const d = mine?.download;
    const link = `<a class="small mono board-repo" data-act="board-open-repo" data-repo="${esc(q.repo)}" title="Open ${esc(q.repo)} on Hugging Face">${esc(q.repo)}</a>`;
    if (d && (d.phase === "downloading" || d.phase === "listing")) {
      const pct = d.total > 0 ? Math.floor((d.done * 100) / d.total) : null;
      return { html: `<span class="chip accent">${pct != null ? `Downloading ${pct}%` : "Listing files"}</span><button type="button" class="btn ghost board-find" data-act="board-cancel" data-k="${esc(m.key)}">Cancel</button>` };
    }
    if (mine?.status === "ready") return { html: `<span class="chip ok" title="${esc(`${q.repo} is on disk`)}">On disk</span><button type="button" class="btn ghost board-find" data-act="board-mine" title="Open My models to serve it">My models</button>` };
    const resume = mine?.status === "partial";
    const full = v.disk === false;
    return { html: `${link}<button type="button" class="btn primary board-find" data-act="board-download" data-k="${esc(m.key)}" ${full ? "disabled" : ""} title="${esc(full ? `Needs ${v.disk_need_gb.toFixed(1)} GB free on the models disk; ${v.disk_free_gb.toFixed(1)} GB are free.` : d?.phase === "failed" ? `The last attempt failed: ${d.error}` : `Downloads ${q.repo} into the models folder; it appears in My models.`)}">${resume ? "Resume" : "Download"} ${gb(q.bytes)}</button>` };
  },
  /** Adds the repo to My models when it is not there, then starts the download: the same two steps as Find a model on Hugging Face. */
  async download(m) {
    const q = m.weights.mlx4;
    await modelsPage.refresh();
    if (!S.models?.some((x) => x.repo === q.repo)) {
      const out = await run(() => invoke("model_add", { repo: q.repo, kind: "checkpoint" }));
      if (!out) return;
      if (!out.supported) toast("warn", `${q.repo} is added, but the active profile's backend does not serve this architecture. Pick the backend it needs in Server settings before serving it.`, 9000);
    }
    if ((await run(() => invoke("model_download", { id: q.repo }))) === undefined) return;
    this.poll(true);
  },
  /** Looks the 4-bit builds up for the shown rows tachyon serves, two at a time; the row's verdict then counts the real size. */
  lookup(rows) {
    for (const m of rows) {
      if (m.hf && m.verdict.family && !m.weights?.quants_checked && !this.quants[m.hf]) {
        this.quants[m.hf] = "wait";
        this.queue.push(m.hf);
      }
    }
    while (this.busy < 2 && this.queue.length) {
      const repo = this.queue.shift();
      this.busy++;
      this.quants[repo] = "load";
      invoke("board_quants", { repo })
        .then((row) => {
          const i = this.data?.models.findIndex((x) => x.hf === repo);
          if (i >= 0) this.data.models[i] = row;
          delete this.quants[repo];
        })
        .catch((e) => { this.quants[repo] = { error: errText(e) }; })
        .finally(() => { this.busy--; this.render(); });
    }
  },
  /** Keeps the rows' download state fresh while a download of one runs, or right after one was asked for. */
  async poll(force = false) {
    if (!this.data || (!force && Date.now() - this.polled < 1500)) return;
    const active = (S.models || []).some((x) => x.download && ["downloading", "listing"].includes(x.download.phase));
    if (!force && !active && Date.now() - this.hot > 5000) return;
    this.polled = Date.now();
    if (force) this.hot = this.polled;
    try { S.models = await invoke("models"); } catch { return; }
    this.render();
  },
};
modelsPage.el.addEventListener("click", async (e) => {
  const b = e.target.closest("[data-act]");
  if (!b || b.disabled) return;
  const r = modelsPage.results?.[Number(b.dataset.i)];
  const bd = modelsPage.board;
  const bm = b.dataset.k && bd.data?.models.find((m) => m.key === b.dataset.k);
  switch (b.dataset.act) {
    case "tab": return modelsPage.setTab(b.dataset.tab);
    case "board-refresh": return bd.show(true);
    case "board-group":
      bd.group = b.dataset.g;
      $$("#board-groups button").forEach((x) => x.classList.toggle("on", x === b));
      return bd.render();
    case "board-sort": bd.sort = b.dataset.k; return bd.render();
    case "board-more": bd.limit = Infinity; return bd.render();
    case "board-showall":
      bd.runs = false;
      $("#board-filters").runs.checked = false;
      return bd.render();
    case "board-open": return bm && run(() => invoke("open_url", { url: `https://huggingface.co/${bm.hf}` }));
    case "board-open-repo": return run(() => invoke("open_url", { url: `https://huggingface.co/${b.dataset.repo}` }));
    case "board-find": return bm && modelsPage.findMlx(bm.hf ? bm.hf.split("/")[1] : bm.name);
    case "board-download": return bm && bd.download(bm);
    case "board-cancel": return bm && run(() => invoke("model_cancel", { id: bm.weights.mlx4.repo }), "Download paused. Resume continues where it stopped.").then(() => bd.poll(true));
    case "board-retry": delete bd.quants[b.dataset.repo]; return bd.render();
    case "board-mine": return modelsPage.setTab("mine");
    case "board-gguf": return bm?.weights?.gguf4 && run(() => invoke("open_url", { url: `https://huggingface.co/${bm.weights.gguf4.repo}/blob/main/${bm.weights.gguf4.file}` }));
    case "board-roadmap-all": bd.roadmapAll = true; return bd.render();
    case "board-src": return run(() => invoke("open_url", { url: b.dataset.url }));
    case "hub-probe": return modelsPage.probe(r);
    case "hub-open": return run(() => invoke("open_url", { url: `https://huggingface.co/${r.id}` }));
    case "hub-add": {
      const out = await run(() => invoke("model_add", { repo: r.id, kind: r.kind || "auto" }));
      if (out) {
        r.added = true;
        modelsPage.renderResults();
        toast(`Added ${out.repo}. Download it from the list above.${out.kind === "other" ? " It is not a model tachyon serves." : ""}`, { kind: out.supported || out.kind !== "checkpoint" ? "info" : "warn" });
        modelsPage.refresh();
      }
      return;
    }
    case "prefix-clear": {
      const ok = await ask({ title: "Clear prefix snapshots?", body: "The server saves the start of long prompts so a repeat request skips most of the prefill. Clearing frees the disk space; the next long requests start slower until the snapshots are rebuilt.", ok: "Clear" });
      if (ok) { await run(() => invoke("prefix_clear"), (m) => m); modelsPage.storage(); }
      return;
    }
    case "pins-clear": {
      const ok = await ask({ title: "Clear pinned prompts?", body: "A pin is a client's last generation request kept whole on disk, so its prefix can be loaded after a start. Clearing deletes every pin; those clients warm up again from their next request.", ok: "Clear" });
      if (ok) { await run(() => invoke("pins_clear"), (m) => m); modelsPage.storage(); }
      return;
    }
    case "reveal-path": return run(() => invoke("reveal", { path: b.dataset.path }));
    case "adopt-found":
      await run(() => invoke("model_adopt", { repo: b.dataset.repo, path: b.dataset.path }), `Added ${b.dataset.repo}; Serve this uses it where it is.`);
      modelsPage.refresh();
      return modelsPage.found();
  }
  const id = b.closest("[data-id]")?.dataset.id;
  const m = S.models?.find((x) => x.id === id);
  if (!m) return;
  switch (b.dataset.act) {
    case "download": await run(() => invoke("model_download", { id })); break;
    case "cancel": await run(() => invoke("model_cancel", { id }), "Download paused. Resume continues where it stopped."); break;
    case "dismiss": await run(() => invoke("model_dismiss", { id })); break;
    case "use": await run(() => invoke("model_use", { id })); break;
    case "adopt": await run(() => invoke("model_adopt", { repo: m.repo, path: b.dataset.path }), "Using that copy where it is."); break;
    case "reveal": await run(() => invoke("reveal", { path: m.path })); break;
    case "hf": await run(() => invoke("open_url", { url: `https://huggingface.co/${m.repo}` })); break;
    case "locate": {
      const path = await ask({ title: `Folder for ${m.name}`, body: "Point at a folder that already holds this model. Leave empty to use the default location.", input: { value: m.located ? m.path : "", placeholder: m.path }, ok: "Use folder" });
      if (path !== null) await run(() => invoke("model_locate", { id, path }));
      break;
    }
    case "delete": {
      const ok = await ask({ title: `Delete ${m.name}?`, body: `Removes the downloaded files in <span class="mono">${esc(m.path)}</span> (${gb(m.on_disk)}). Files this app did not download stay. This cannot be undone.`, ok: "Delete", danger: true });
      if (ok) await run(() => invoke("model_delete", { id }), (r) => r);
      break;
    }
    case "forget": await run(() => invoke("model_forget", { id })); break;
  }
  modelsPage.refresh();
  if (["delete", "download"].includes(b.dataset.act)) modelsPage.storage();
});

/* ---------- settings page ---------- */
const settingsPage = {
  el: $("#page-settings"),
  advanced: false,
  checkTimer: 0,
  async show() {
    if (!S.schema) S.schema = await invoke("schema");
    const pv = await invoke("profile_get");
    S.saved = { ...pv.values };
    S.draft = { ...pv.values };
    S.profileView = pv;
    this.render();
  },
  control(s) {
    const v = S.draft[s.key] ?? "";
    const id = `f-${s.key}`;
    switch (s.type) {
      case "switch":
        return `<label class="switch"><input type="checkbox" id="${id}" data-key="${s.key}" ${v === "1" ? "checked" : ""}><span></span></label>`;
      case "toggle": {
        const on = (v || s.default) === "1";
        return `<label class="switch"><input type="checkbox" id="${id}" data-key="${s.key}" ${on ? "checked" : ""}><span></span></label>`;
      }
      case "choice":
        return `<select id="${id}" data-key="${s.key}">${s.options.map((o) => `<option value="${o}" ${(v || s.default) === o ? "selected" : ""}>${o}${o === s.default ? " (default)" : ""}</option>`).join("")}</select>`;
      case "slider": {
        const cur = v || s.default;
        return `<span class="small muted">${esc(s.low)}</span><input type="range" class="slider" id="${id}" data-key="${s.key}" min="${s.min}" max="${s.max}" step="${s.step}" value="${esc(cur)}"><span class="small muted">${esc(s.high)}</span>`;
      }
      case "secret":
        return `<input type="password" id="${id}" data-key="${s.key}" value="${esc(v)}" placeholder="not set" spellcheck="false" autocomplete="off">
          <button class="btn ghost" data-act="secret-new" data-for="${s.key}" title="Generate a random token">New</button>
          <button class="btn ghost" data-act="secret-copy" data-for="${s.key}" title="Copy">${ICON.copy}</button>`;
      case "json":
        return `<textarea id="${id}" data-key="${s.key}" rows="2" spellcheck="false" placeholder="not set">${esc(v)}</textarea>`;
      default: {
        const type = s.type === "secret" ? "password" : "text";
        const ph = s.default ? `${s.default} (default)` : s.type === "path" ? "not set" : "not set";
        const find = s.key === "--mesh" ? `<button class="btn" data-act="mesh-find" title="Look for mesh workers on the network">Find</button>` : "";
        return `<input type="${type}" id="${id}" data-key="${s.key}" value="${esc(v)}" placeholder="${esc(ph)}" spellcheck="false" autocomplete="off" ${find ? 'class="with-btn"' : ""}>${find}`;
      }
    }
  },
  // The backend the draft runs on; a backend this app does not know reads
  // every setting, as in settings.rs.
  backend() {
    return S.draft["--backend"] || S.schema.find((x) => x.key === "--backend")?.default || "";
  },
  applies(s, backend) {
    const known = S.schema.find((x) => x.key === "--backend")?.options || [];
    return s.worker || !known.includes(backend) || s.backends.includes(backend);
  },
  render() {
    const backend = this.backend();
    const set = (s) => (S.draft[s.key] ?? "") !== "";
    // A row the backend does not read shows only while it holds a value, so
    // the value can be seen and cleared; validation says it is ignored.
    const hidden = S.schema.filter((s) => !this.applies(s, backend) && !set(s)).length;
    const groups = [];
    for (const s of S.schema) {
      let g = groups.find((x) => x.name === s.group);
      if (!g) groups.push((g = { name: s.group, items: [] }));
      g.items.push(s);
    }
    this.el.innerHTML = `
      <div class="settings-head">
        <span class="muted">Profile</span><b>${esc(S.snap?.profile || "")}</b>
        <span class="spacer"></span>
        <label class="row small muted">Advanced <span class="switch"><input type="checkbox" id="adv" ${this.advanced ? "checked" : ""}><span></span></span></label>
        <button class="btn" data-act="new">New profile</button>
        <button class="btn ghost danger" data-act="delete">Delete</button>
      </div>
      ${hidden ? `<div class="small muted">Showing what the ${esc(backend)} backend reads; ${hidden === 1 ? "1 setting of another backend is" : `${hidden} settings of other backends are`} hidden.</div>` : ""}
      ${groups.map((g) => {
        const items = g.items.filter((s) => set(s) || (this.applies(s, backend) && (this.advanced || !s.advanced)));
        if (!items.length) return "";
        return `<div class="card group"><div class="group-head"><h3>${esc(g.name)}</h3></div>
          ${items.map((s) => `<div class="setting${this.applies(s, backend) ? "" : " ignored"}" data-row="${s.key}">
            <div><span class="name">${esc(s.label)}</span><span class="key">${esc(s.key)}</span>
              <div class="help">${esc(s.help)}</div></div>
            <div class="control">${this.control(s)}</div>
            ${s.key === "--mesh" ? `<div class="mesh-found stack" id="mesh-found" hidden></div>` : ""}</div>`).join("")}
        </div>`;
      }).join("")}
      <div class="save-bar">
        <pre class="cmd selectable" id="cmd-preview"></pre>
        <div class="row"><button class="btn" data-act="revert">Revert</button><button class="btn primary" data-act="save">Save</button></div>
      </div>`;
    $("#adv").addEventListener("change", (e) => { this.advanced = e.target.checked; this.render(); });
    this.decorate(S.profileView);
  },
  read(input) {
    const s = S.schema.find((x) => x.key === input.dataset.key);
    let v;
    if (s.type === "switch") v = input.checked ? "1" : "";
    else if (s.type === "toggle") v = input.checked ? "1" : "0";
    else v = input.value.trim();
    if (s.type !== "switch" && v === s.default) v = "";
    if (v === "") delete S.draft[s.key];
    else S.draft[s.key] = v;
    // Another backend reads other settings: show its rows.
    if (s.key === "--backend") this.render();
    clearTimeout(this.checkTimer);
    this.checkTimer = setTimeout(async () => {
      try { this.decorate(await invoke("profile_check", { values: S.draft })); } catch {}
    }, 200);
  },
  decorate(pv) {
    if (!pv) return;
    $("#cmd-preview").textContent = pv.command;
    for (const row of $$("[data-row]", this.el)) {
      const key = row.dataset.row;
      const issue = pv.issues.find((i) => i.key === key);
      // A problem takes the place of the row's help line, so a message
      // appearing 200 ms after a keystroke does not push the rows below it.
      const help = $(".help", row);
      help.dataset.base ??= help.textContent;
      let text = help.dataset.base;
      if (issue) text = issue.message;
      else if (pv.speed && key === pv.speed.key) {
        // One row also says what speed to expect: the memory budget on mlx, the backend on cpu.
        const sp = pv.speed;
        text += sp.high > 0
          ? ` Expect about ${sp.low.toFixed(0)}-${sp.high.toFixed(0)} tok/s decoding (${sp.note}; ${sp.source}).`
          : ` ${sp.note}.`;
      }
      if (help.textContent !== text) help.textContent = text;
      help.classList.toggle("err", !!issue?.error);
      help.classList.toggle("warn", !!issue && !issue.error);
      row.classList.toggle("field-error", !!issue?.error);
      row.classList.toggle("changed", (S.draft[key] ?? "") !== (S.saved[key] ?? ""));
    }
  },
};
settingsPage.el.addEventListener("input", (e) => { if (e.target.dataset.key) settingsPage.read(e.target); });
settingsPage.el.addEventListener("change", (e) => {
  if (e.target.dataset.key) return settingsPage.read(e.target);
  const addr = e.target.dataset.meshAddr;
  if (!addr) return;
  const input = $(`[data-key="--mesh"]`, settingsPage.el);
  const list = input.value.split(/[\s,]+/).filter(Boolean).filter((x) => x !== addr);
  if (e.target.checked) list.push(addr);
  input.value = list.join(", ");
  settingsPage.read(input);
});
async function findWorkers() {
  const box = $("#mesh-found", settingsPage.el);
  if (!box) return;
  box.hidden = false;
  box.innerHTML = `<div class="small muted">Looking for mesh workers on the network...</div>`;
  let found;
  try { found = await invoke("mesh_discover"); } catch (err) { box.replaceChildren(errorText(errText(err))); return; }
  const have = ($(`[data-key="--mesh"]`, settingsPage.el)?.value || "").split(/[\s,]+/).filter(Boolean);
  box.innerHTML = found.length
    ? `<div class="small muted">Tick the workers this computer should use, in pipeline order.</div>` + found.map((f) => `<label class="row small">
        <input type="checkbox" data-mesh-addr="${esc(f.addr)}" ${have.includes(f.addr) ? "checked" : ""}>
        <b>${esc(f.name)}</b><span class="mono">${esc(f.addr)}</span><span class="faint">${esc([f.model, f.backend].filter(Boolean).join(", "))}</span></label>`).join("")
    : `<div class="small muted">No mesh workers found. On the other computer, press Share as a worker on Tachyon's Server page; it needs the same network and this mesh token.</div>`;
}
settingsPage.el.addEventListener("click", async (e) => {
  const b = e.target.closest("[data-act]");
  if (!b) return;
  switch (b.dataset.act) {
    case "save": {
      const pv = await run(() => invoke("profile_save", { values: S.draft }), "Saved.");
      if (pv) { S.saved = { ...pv.values }; S.draft = { ...pv.values }; S.profileView = pv; settingsPage.decorate(pv); }
      break;
    }
    case "revert": S.draft = { ...S.saved }; settingsPage.render(); break;
    case "mesh-find": b.disabled = true; await findWorkers(); b.disabled = false; break;
    case "secret-new": {
      const input = $(`[data-key="${b.dataset.for}"]`, settingsPage.el);
      const bytes = crypto.getRandomValues(new Uint8Array(16));
      input.value = Array.from(bytes, (x) => x.toString(16).padStart(2, "0")).join("");
      settingsPage.read(input);
      break;
    }
    case "secret-copy": {
      const v = $(`[data-key="${b.dataset.for}"]`, settingsPage.el).value;
      if (v) await copy(v);
      break;
    }
    case "new": {
      const name = await ask({ title: "New profile", body: "Starts as a copy of the current profile.", input: { placeholder: "Name" }, ok: "Create" });
      if (name) { await run(() => invoke("profile_create", { name })); settingsPage.show(); }
      break;
    }
    case "delete": {
      const ok = await ask({ title: `Delete profile ${S.snap.profile}?`, ok: "Delete", danger: true });
      if (ok) { await run(() => invoke("profile_delete")); settingsPage.show(); }
      break;
    }
  }
});

/* ---------- agents page ---------- */
function ternCard(t) {
  if (!t || (!t.found && !t.added.length)) return "";
  const added = t.added.length > 0;
  const chips = !t.found ? `<span class="chip">Not found</span>`
    : t.stale ? `<span class="chip warn">Out of date</span>`
    : added ? `<span class="chip ok">Added</span>` : `<span class="chip ok">Installed</span>`;
  const note = t.error ? esc(t.error)
    : added ? `${esc(t.added.join(", "))} ${t.added.length > 1 ? "are" : "is"} in Tern's agent list.${t.stale ? " The server address or model changed since: update them." : ""}`
    : "Adds omp and Claude Code to Tern's agent chat, pointed at this server. Other Tern settings stay as they are; the file is backed up first.";
  const miss = t.missing.length ? `<div class="small muted">${t.missing.map(esc).join(" ")}</div>` : "";
  return `
      <div class="card agent" data-key="tern" data-id="tern">
        <div class="stack">
          <div class="row"><h3>Tern</h3><span class="chip">ACP</span>${chips}</div>
          <div class="small muted">${note}</div>${miss}
        </div>
        <div class="row">
          ${added ? `<button class="btn" data-act="tern-remove">Remove</button>` : ""}
          <button class="btn ${!added || t.stale ? "primary" : ""}" data-act="tern-add" ${t.found && !t.error ? "" : "disabled"}>${added ? (t.stale ? "Update" : "Rewrite") : "Add to Tern"}</button>
        </div>
        <div class="snippets">
          <details class="snippet" data-key="tern-0"><summary>settings.json (agents.custom)</summary>
            <div class="code"><pre class="selectable">${esc(t.snippet)}</pre><button class="btn" data-act="tern-copy">${ICON.copy} Copy</button></div>
          </details>
        </div>
      </div>`;
}

const agentsPage = {
  el: $("#page-agents"),
  list: null,
  timer: 0,
  async show() {
    if (!this.list) {
      this.el.innerHTML = `<div class="muted">Terminal coding agents and editor setups that use this server. Each card starts one pointed at it, or writes the settings so it uses it by default.</div>
        <div class="card row wrap">
          <div style="flex:1;min-width:240px"><h3>Working folder</h3><div class="small muted">Agents open in a new terminal window in this folder, pointed at the local server. Your own agent configs are not changed.</div></div>
          <input type="text" id="agent-cwd" style="width:340px" placeholder="home folder" spellcheck="false">
        </div>
        <div class="card row wrap">
          <div style="flex:1;min-width:240px"><h3>Terminal</h3><div class="small muted">Where Open in terminal starts an agent. A command of your own gets the launcher script as <code>{script}</code> (else as its last word) and the folder as <code>{cwd}</code>.</div></div>
          <div class="row wrap"><select id="agent-term"></select>
          <input type="text" id="agent-term-cmd" style="width:340px" placeholder="wezterm start --cwd {cwd} -- {script}" spellcheck="false" hidden></div>
        </div>
        <div id="agent-list" class="stack"></div>`;
      this.list = $("#agent-list", this.el);
      S.prefs = await invoke("prefs_get");
      $("#agent-cwd").value = S.prefs.agent_cwd || "";
      this.terminals();
    }
    this.refresh();
  },
  async terminals() {
    try { S.terms = await invoke("terminals"); } catch { S.terms = { terminals: [], auto: null }; }
    const cur = S.prefs.terminal || "";
    const known = S.terms.terminals;
    const custom = cur !== "" && !known.some((t) => t.id === cur);
    const auto = known.find((t) => t.id === S.terms.auto)?.name;
    const shown = known.filter((t) => t.found || t.id === cur);
    $("#agent-term").innerHTML = [`<option value="">Automatic${auto ? ` (${esc(auto)})` : ""}</option>`]
      .concat(shown.map((t) => `<option value="${esc(t.id)}">${esc(t.name)}${t.found ? "" : " (not found)"}</option>`))
      .concat([`<option value="custom">Custom command</option>`]).join("");
    $("#agent-term").value = custom ? "custom" : cur;
    $("#agent-term-cmd").hidden = !custom;
    $("#agent-term-cmd").value = custom ? cur : "";
  },
  tick() {
    if (Date.now() - this.timer > 5000) this.refresh();
  },
  async refresh() {
    this.timer = Date.now();
    try { S.agents = await invoke("agents_list"); } catch { return; }
    try { S.tern = await invoke("tern_state"); } catch { S.tern = null; }
    try { S.connect = await invoke("connect_list"); } catch { S.connect = []; }
    const live = ["ready", "external"].includes(S.snap?.server.phase);
    const conOf = (a) => S.connect.find((c) => c.id === a.id);
    morph(this.list, ternCard(S.tern) + S.agents.map((a) => {
      const con = conOf(a);
      const conChip = con?.connected && con.stale ? `<span class="chip warn">Default, out of date</span>` : "";
      const conBtns = !con || !a.installed ? "" : con.connected
        ? `${con.stale ? `<button class="btn primary" data-act="connect">Update</button>` : `<button class="btn" disabled title="${esc(a.name)} uses tachyon by default">Active</button>`}<button class="btn ghost" data-act="disconnect">Disconnect</button>`
        : `<button class="btn ghost" data-act="connect" ${con.blocked ? "disabled" : ""} title="Write the tachyon settings into ${esc(con.file)}">Make default</button>`;
      return `
      <div class="card agent" data-key="${esc(a.id)}" data-id="${esc(a.id)}">
        <div class="stack">
          <div class="row"><h3>${esc(a.name)}</h3><span class="chip">${esc(a.wire)}</span>
            ${a.binary ? (a.installed ? `<span class="chip ok">Installed</span>` : `<span class="chip">Not found on PATH</span>`) : ""}${conChip}</div>
          <div class="small muted">${esc(a.note)}${con?.connected ? ` Plain <code>${esc(a.binary)}</code> in any terminal uses tachyon too.` : ""}</div>
          ${con?.blocked ? `<div class="small faint">${esc(con.blocked)}</div>` : ""}
        </div>
        <div class="row">${conBtns}${a.launch ? `<button class="btn ${live ? "primary" : ""}" data-act="launch" ${a.installed ? "" : "disabled"}>${ICON.term} ${live ? "Open in terminal" : "Start server and open"}</button>` : ""}</div>
        <div class="snippets">${a.snippets.map((s, i) => `
          <details class="snippet" data-key="${esc(a.id)}-${i}"><summary>${esc(s.title)}</summary>
            <div class="code"><pre class="selectable">${esc(s.text)}</pre><button class="btn" data-act="copy" data-i="${i}">${ICON.copy} Copy</button></div>
          </details>`).join("")}</div>
      </div>`;
    }).join(""));
  },
};
agentsPage.el.addEventListener("click", async (e) => {
  const b = e.target.closest("[data-act]");
  if (!b || b.disabled) return;
  const id = b.closest("[data-id]")?.dataset.id;
  if (id === "tern") {
    if (b.dataset.act === "tern-copy") return copy(S.tern?.snippet || "");
    const remove = b.dataset.act === "tern-remove";
    if (remove && !(await ask({ title: "Remove from Tern?", body: "The tachyon agents leave Tern's agent list. Nothing else in Tern changes.", ok: "Remove" }))) return;
    await run(() => invoke("tern_apply", { remove }), (msg) => msg);
    return agentsPage.refresh();
  }
  const a = S.agents?.find((x) => x.id === id);
  if (!a) return;
  if (b.dataset.act === "copy") return copy(a.snippets[Number(b.dataset.i)].text);
  if (b.dataset.act === "connect" || b.dataset.act === "disconnect") {
    const on = b.dataset.act === "connect";
    const con = S.connect.find((c) => c.id === id);
    const body = id === "omp"
      ? `Adds a tachyon provider to <span class="mono">${esc(con.file)}</span> and makes it the default model in <span class="mono">config.yml</span> next to it, so <code>omp</code> started anywhere, with your own profile, talks to tachyon. A provider of your own named tachyon is commented out until Disconnect, which also puts the default model back. Copies of both files as they are now stay next to them (<span class="mono">.before-tachyon</span>).`
      : `Writes the server address and model into <span class="mono">${esc(con.file)}</span>, so <code>${esc(a.binary)}</code> started anywhere talks to tachyon. A copy of the file as it is now stays next to it (<span class="mono">.before-tachyon</span>), and Disconnect puts back the values it replaced.`;
    if (on && !con.connected && !(await ask({
      title: `Make tachyon the default for ${a.name}?`,
      body,
      ok: "Make default",
    }))) return;
    await run(() => invoke("agent_connect", { id, on }), (m) => m);
    return agentsPage.refresh();
  }
  if (b.dataset.act === "launch") {
    const cwd = $("#agent-cwd").value.trim();
    const launch = (trustForeign) => run(() => invoke("agent_launch", { id, cwd: cwd || null, trustForeign }), (out) => out.message || null);
    const out = await launch(false);
    if (out?.confirm && (await ask({ title: "Server not started by Tachyon", body: esc(out.confirm), ok: "Open anyway" }))) await launch(true);
  }
});
$("#page-agents").addEventListener("change", async (e) => {
  const id = e.target.id;
  if (id === "agent-cwd") return run(() => invoke("prefs_set", { prefs: { agent_cwd: e.target.value } }));
  if (id !== "agent-term" && id !== "agent-term-cmd") return;
  const cmd = $("#agent-term-cmd");
  if (id === "agent-term" && e.target.value === "custom") {
    cmd.hidden = false;
    return cmd.focus();
  }
  const v = id === "agent-term" ? e.target.value : cmd.value.trim();
  if (id === "agent-term") cmd.hidden = true;
  if ((await run(() => invoke("prefs_set", { prefs: { terminal: v } }))) === undefined) return;
  S.prefs.terminal = v;
  agentsPage.terminals();
});

/* ---------- agent page: ACP agents (omp, Claude Code) in the window ---------- */
const AC = window.agentCore;
/* The Model choice that opens Settings, where cloud models are added with
   the user's own key. */
const CLOUD_PICK = "+cloud";
const CLOUD_ENTRY = { value: CLOUD_PICK, name: "Cloud models..." };
const PLUS = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 3v10M3 8h10"/></svg>';
// Where each chat or session was scrolled to when it was left.
const scrolls = new WeakMap();
/* The Tachyon agent (`src/builtin_agent.rs`): its id, and its sessions' keys. */
const BUILTIN = "tachyon-builtin";
const isBuiltin = (key) => key > 1048576;
/* On the computer the screen is Tachy's: the main window's voice hands
   anything about it to Tachy's agent (`tachy_ask`), which shows its cards
   and questions in Tachy's panel. */
const REQUEST = { type: "object", properties: { request: { type: "string", description: "What the user wants, in full, in the user's own language." } }, required: ["request"] };
const ASK_TACHY = {
  type: "function",
  name: "ask_tachy",
  description: "Hands a request to Tachy, the helper on this Mac that sees every window on its screen and can click, type, press keys, scroll and open apps there; it answers in text. Use it for anything about what is on the screen or in the user's other apps.",
  parameters: REQUEST,
};
const TACHY_LINE = "You can also see and use the user's Mac: for anything about its screen or the apps on it, call ask_tachy with the request in full and, before it answers, say in a few words that you are on it; then tell the result briefly.";
// Tachy reads the screen on macOS only (`src/mac_screen.rs`).
const SCREEN = document.documentElement.classList.contains("mac");
const askTachy = (args) => invoke("tachy_ask", { text: String(args.request || "") }).catch((e) => errText(e));

const agentPage = {
  el: $("#page-agent"),
  shown: undefined,
  ready: false,
  list: [],
  active: null,
  kinds: null,
  /* The Tachyon agent's Model and Thinking for its next session. */
  choices: null,
  frame: 0,
  opening: 0,
  synced: 0,
  async show() {
    if (!this.ready) {
      this.ready = true;
      this.el.innerHTML = `<div class="chat">
        <aside class="chat-list"><button class="btn new" data-act="acp-new">${PLUS}New session</button><div id="acp-items" class="chat-items"></div></aside>
        <section class="chat-main">
          <div class="chat-head" id="acp-head"></div>
          <div class="chat-log" id="acp-log"></div>
          ${Composer.html({ id: "acp", placeholder: "Message the agent", enter: "send", hint: true, mic: true, talk: true })}
        </section></div>`;
      this.pin = window.chatCore.follow($("#acp-log"));
      this.c = Composer.mount($("#acp-form"), {
        enter: "send",
        onSend: (text) => { this.pin.stick(); this.send(text); },
        onStop: () => {
          const s = this.current();
          if (s?.key != null) invoke("acp_cancel", { key: s.key }).catch((err) => toast(errText(err), { kind: "error" }));
        },
        onOpt: (id, v) => this.choose(id, v),
        voice: { key: "agent", talk: () => this.talkOptions() },
      });
      AC.wireFolds(this.el, () => this.current());
    }
    cloudModels(true);
    if (!this.kinds) {
      try { this.kinds = await invoke("acp_agents"); } catch (e) { this.kinds = { agents: [], missing: [errText(e)], cwd: "" }; }
    }
    this.choices = await invoke("builtin_choices").catch(() => null);
    await this.sync();
    this.renderAll();
    this.c.focus();
  },
  tick() {
    this.hint();
    // Only on a change: a repaint replaces the buttons a click may be on.
    if (Date.now() - this.synced > 3000) this.sync().then((changed) => { if (changed) this.renderAll(); });
  },
  current() { return this.list.find((s) => s.id === this.active) || null; },
  /* Sessions live in the app, not the page: a phone may have opened one.
     Says whether the list changed. */
  async sync() {
    if (this.opening) return false;
    this.synced = Date.now();
    let all;
    try { all = await invoke("acp_sessions"); } catch { return false; }
    let changed = false;
    for (const m of all) {
      const s = this.list.find((x) => x.key === m.key);
      if (s) { if (m.title && m.title !== s.title) { s.title = m.title; changed = true; } continue; }
      this.follow(this.add({ key: m.key, name: m.name, cwd: m.cwd, title: m.title || "Session" }), false);
      changed = true;
    }
    return changed;
  },
  add({ key = null, name, cwd, title }) {
    const s = { id: key != null ? `k${key}` : `n${Date.now()}`, key, name, cwd, title, st: AC.session(), gone: false };
    this.list.unshift(s);
    this.list.sort((a, b) => (b.key ?? Infinity) - (a.key ?? Infinity));
    return s;
  },
  follow(s) {
    AC.follow(s.st, (after) => invoke("acp_events", { key: s.key, after }), () => this.schedule(), () => s.gone);
  },
  /* The agent the start card has picked. */
  picked() { return S.acpAgent || this.kinds?.agents[0]?.id || ""; },
  /* The select options of the composer's popover: the session's, or before
     the first message the Tachyon agent's own. */
  options() {
    const s = this.current();
    if (!s) return this.picked() === BUILTIN ? this.choices || [] : [];
    if (s.st.ended || s.key == null) return [];
    return (s.st.options || []).filter((o) => o.type === "select" && ((o.options || []).length > 1 || (isBuiltin(s.key) && o.id === "model")));
  },
  async choose(id, value) {
    if (value === CLOUD_PICK) { this.c.pop.show(false); go("prefs"); return; }
    const s = this.current();
    try {
      if (!s) this.choices = await invoke("builtin_choose", { option: id, value });
      else if (s.key != null) {
        const opts = await invoke("acp_option", { key: s.key, option: id, value });
        if (Array.isArray(opts)) s.st.options = opts;
      }
    } catch (err) { toast(errText(err), { kind: "error" }); }
    this.renderAll();
  },
  hint() {
    if (!this.c) return;
    const s = this.current();
    this.c.setBusy(!!(s?.st.busy && s.key != null));
    this.c.setHint(s?.st.ended ? "This session is over. Type to start a new one." : !s && !this.kinds?.agents.length ? "No agent to run: see below." : "");
  },
  renderAll() {
    morph($("#acp-items"), this.list.map((s) => `<div class="chat-item ${s.id === this.active ? "active" : ""}" data-key="${esc(s.id)}"><button class="chat-item-main" data-act="acp-open" data-id="${esc(s.id)}"><span class="dot ${s.st.ended ? "" : s.st.busy ? "warn" : "ok"}"></span><span class="chat-item-title">${esc(s.title)}</span></button></div>`).join("") || `<div class="small faint chat-none">No sessions yet.</div>`);
    this.renderHead();
    this.renderLog();
    const s = this.current();
    const opts = this.options();
    this.c.setPill(AC.pillText(opts, s ? s.st.agent?.name || s.name : ""), !opts.length);
    this.c.setPop(AC.groups(opts, CLOUD_ENTRY));
    this.hint();
  },
  renderHead() {
    const s = this.current();
    const head = $("#acp-head");
    if (!s) { morph(head, `<span class="chat-title muted" data-key="t">An agent works in a folder of yours, with the model this server runs or a cloud model.</span>`); return; }
    morph(head, `<b class="chat-title" data-key="t" title="${esc(s.cwd)}">${esc(s.name)} <span class="faint mono small">${esc(s.cwd.replace(/^\/Users\/[^/]+/, "~"))}</span></b><span class="small faint" data-key="usage">${esc(AC.usageText(s.st.usage))}</span><button class="btn ghost" data-key="end" data-act="acp-close">${s.st.ended ? "Remove" : "End"}</button>`);
  },
  renderLog() {
    const log = $("#acp-log");
    const s = this.current();
    const switched = this.shown !== s;
    if (switched) {
      if (this.shown) scrolls.set(this.shown, this.pin.save());
      // Items of two sessions share keys: a node must never be taken for the other's.
      log.replaceChildren();
    }
    this.shown = s;
    if (!s) {
      const k = this.kinds || { agents: [], missing: [] };
      const pick = this.picked();
      morph(log, `<div class="agent-start" data-key="start">
        <h3>Start an agent</h3>
        <div class="small muted">A coding agent (omp, Claude Code) reads and edits files in the folder you pick and runs commands there, with the model this server runs; it asks before a shell command. The Tachyon agent needs nothing installed: it answers with the server's model or a cloud model you picked, works on files there, fetches pages and runs JavaScript, and asks before it changes a file. File edits show up below as diffs. Its model and thinking level are on the button in the message box: the Tachyon agent's before the first message, a coding agent's once the session has started.</div>
        <div class="row wrap">
          <label class="small muted row">Agent <select id="acp-agent" ${k.agents.length ? "" : "disabled"}>${k.agents.map((a) => `<option value="${esc(a.id)}" ${a.id === pick ? "selected" : ""}>${esc(a.name)}</option>`).join("") || `<option>None found</option>`}</select></label>
          <label class="small muted row" style="flex:1">Folder <input type="text" id="acp-cwd" style="flex:1" placeholder="home folder" spellcheck="false" value="${esc(S.acpCwd ?? k.cwd ?? "")}"></label>
        </div>
        ${(k.missing || []).map((m) => `<div class="small faint">${esc(m)}</div>`).join("")}
        <div class="small faint">Type below to start.</div>
      </div>`);
      return;
    }
    AC.paint(log, s.st, s.cwd);
    if (switched) this.pin.restore(scrolls.get(s));
    else this.pin.after();
  },
  schedule() {
    if (this.frame) return;
    this.frame = requestAnimationFrame(() => {
      this.frame = 0;
      if (S.page !== "agent") return;
      this.renderAll();
    });
  },
  /* Opens a session of the agent and folder picked on the start card. */
  async open() {
    const agent = $("#acp-agent")?.value || S.acpAgent || this.kinds?.agents[0]?.id;
    const cwd = $("#acp-cwd")?.value.trim() ?? S.acpCwd ?? "";
    if (!agent) throw new Error("No agent to run.");
    S.acpAgent = agent;
    S.acpCwd = cwd;
    const name = this.kinds.agents.find((a) => a.id === agent)?.name || agent;
    const s = this.add({ name, cwd: cwd || "~", title: "New session" });
    s.st.busy = true;
    s.st.status = `Starting ${name}; a stopped server loads the model first`;
    this.active = s.id;
    this.renderAll();
    const start = (trustForeign) => invoke("acp_open", { agent, cwd: cwd || null, trustForeign });
    this.opening += 1;
    try {
      let out = await start(false);
      if (out.confirm) {
        if (!(await ask({ title: "Server not started by Tachyon", body: esc(out.confirm), ok: "Start anyway" }))) throw new Error("Not started.");
        out = await start(true);
      }
      s.key = out.key;
      s.id = `k${out.key}`;
      s.cwd = out.cwd;
      this.active = s.id;
      s.st.status = "";
      this.follow(s);
      return s;
    } catch (e) {
      s.st.busy = false;
      s.st.ended = { code: null, stderr: "" };
      s.st.items.push({ type: "note", level: "err", text: errText(e) });
      throw e;
    } finally {
      this.opening -= 1;
      this.renderAll();
    }
  },
  // The voice is the agent's: what needs doing it hands to the session on
  // screen (`ask_agent`), whose model and tools do it, and it says the answer.
  talkOptions() {
    const s = this.current();
    const soFar = (s ? s.st.items : [])
      .filter((i) => i.type === "user" || i.type === "text")
      .map((i) => ({ role: i.type === "user" ? "user" : "assistant", content: i.text }));
    return {
      instructions: window.Realtime.context(soFar, 6000, SCREEN ? `${window.Realtime.AGENT_VOICE} ${TACHY_LINE}` : window.Realtime.AGENT_VOICE),
      tools: [
        { ...window.Realtime.ASK_AGENT, description: "Hands a request to the agent of this session, which works on the files in its folder, fetches pages and runs JavaScript (a coding agent also runs commands there); it answers in text. Use it for anything about the files or the work in hand." },
        ...(SCREEN ? [ASK_TACHY] : []),
      ],
      call: (name, args) => (name === "ask_agent" ? this.ask(String(args.request || "")) : name === "ask_tachy" ? askTachy(args) : "There is no such function."),
    };
  },
  // A request the voice hands to the agent: sent as if typed, and answered
  // with the agent's words once its turn ends.
  async ask(text) {
    text = text.trim();
    if (!text) return "The request was empty.";
    if (this.current()?.st.busy) return "The agent is still busy with the last request.";
    const s = await this.send(text);
    if (!s?.key) return "The agent did not start.";
    while (s.st.busy && Voice.talking()) await new Promise((r) => setTimeout(r, 300));
    const items = s.st.items;
    let from = items.length;
    while (from > 0 && items[from - 1].type !== "user") from--;
    const words = items.slice(from).filter((i) => i.type === "text" || (i.type === "note" && i.level === "err")).map((i) => i.text).join("\n").trim();
    return (words || "The agent finished without saying anything.").slice(0, 6000);
  },
  async send(text) {
    let s = this.current();
    try {
      if (!s || s.st.ended) s = await this.open();
    } catch { return null; }
    if (s.title === "New session") s.title = text.replace(/\s+/g, " ").slice(0, 48);
    s.st.busy = true;
    this.renderAll();
    try {
      await invoke("acp_prompt", { key: s.key, text });
    } catch (e) {
      s.st.busy = false;
      s.st.items.push({ type: "note", level: "err", text: errText(e) });
      this.renderAll();
    }
    return s;
  },
};
agentPage.el.addEventListener("click", async (e) => {
  const b = e.target.closest("[data-act]");
  if (!b || b.disabled) return;
  const s = agentPage.current();
  if (b.dataset.act === "acp-new") { agentPage.active = null; return agentPage.renderAll(); }
  if (b.dataset.act === "acp-open") { agentPage.active = b.dataset.id; return agentPage.renderAll(); }
  if (!s) return;
  if (b.dataset.act === "acp-answer") {
    const id = JSON.parse(b.dataset.ask);
    AC.apply(s.st, { kind: "answered", id });
    agentPage.renderAll();
    return invoke("acp_answer", { key: s.key, id, option: b.dataset.opt }).catch((err) => toast(errText(err), { kind: "error" }));
  }
  if (b.dataset.act === "acp-close") {
    if (!s.st.ended && s.st.busy && !(await ask({ title: `End ${s.name}?`, body: "It is still working; ending stops it.", ok: "End", danger: true }))) return;
    // A stopped agent's session stays in the app until it is closed too.
    if (s.key != null) invoke("acp_close", { key: s.key }).catch(() => {});
    if (s.st.ended) {
      s.gone = true;
      agentPage.list = agentPage.list.filter((x) => x !== s);
      agentPage.active = agentPage.list[0]?.id ?? null;
    }
    agentPage.renderAll();
  }
});
agentPage.el.addEventListener("change", (e) => {
  if (e.target.id === "acp-agent") { S.acpAgent = e.target.value; agentPage.renderAll(); }
});

/* ---------- chat page ---------- */
const { splitThink, chatStream } = window.chatCore;
const EXAMPLES = [
  "Explain how attention works in a transformer",
  "Write a Python function that merges two sorted lists",
  "What are the trade-offs of running a model locally?",
  "Help me draft a short, polite follow-up email",
];
const chatPage = {
  el: $("#page-chat"),
  search: "",
  ready: false,
  saveTimer: 0,
  frame: 0,
  shown: undefined,
  noModel: false,
  async show() {
    cloudModels(true).then(() => { if (S.page === "chat") this.renderAll(); });
    this.checkModel();
    if (!this.ready) {
      this.ready = true;
      this.el.innerHTML = `<div class="chat">
        <aside class="chat-list"><button class="btn new" data-act="chat-new">${PLUS}New chat</button><div id="chat-items" class="chat-items"></div></aside>
        <section class="chat-main">
          <div class="chat-head" id="chat-head">
            <b class="chat-title" id="chat-title"></b>
            <button class="btn ghost icon" id="chat-menu-btn" data-act="chat-menu" aria-haspopup="true" aria-expanded="false" aria-label="Chat settings" title="Chat settings"><svg viewBox="0 0 20 20" aria-hidden="true"><circle cx="4.5" cy="10" r="1.2"/><circle cx="10" cy="10" r="1.2"/><circle cx="15.5" cy="10" r="1.2"/></svg></button>
            <div class="pop down" id="chat-menu" hidden></div>
          </div>
          <div class="chat-log" id="chat-log"></div>
          ${Composer.html({ id: "chat", placeholder: "Message the model", enter: "send", hint: true, mic: true, talk: true })}
        </section></div>`;
      this.pin = window.chatCore.follow($("#chat-log"));
      this.menu = Composer.pop($("#chat-menu"), (id, v) => this.menuOpt(id, v), [$("#chat-menu-btn")]);
      this.c = Composer.mount($("#chat-form"), {
        enter: "send",
        onSend: (text) => this.send(this.current(true), text),
        onStop: () => { if (S.chatBusy) invoke("chat_stop", { id: S.chatBusy.id }); },
        onOpt: (id, v) => this.composerOpt(id, v),
        voice: { key: "chat", talk: () => this.talkOptions() },
      });
      Voice.subscribe(() => this.hint());
      window.chatCore.wireFolds(this.el, window.chatCore.messageByKey(() => this.current(false)?.messages || []));
      try {
        const saved = await invoke("chats_load");
        if (Array.isArray(saved) && !S.chats.length) S.chats = saved;
      } catch {}
    }
    this.renderAll();
    this.c.focus();
  },
  tick() { this.hint(); },
  /* Whether there is a model to ask at all: none on disk and served, no
     server elsewhere, no cloud model. */
  async checkModel() {
    try {
      const models = await invoke("models");
      const serving = ["ready", "external"].includes(S.snap?.server.phase);
      const none = !serving && !S.snap?.remote && !(S.cloudModels || []).length && !(models || []).some((m) => m.in_use && m.status === "ready");
      if (none !== this.noModel) { this.noModel = none; if (S.page === "chat") this.renderLog(); }
    } catch {}
  },
  current(create) {
    let c = S.chats.find((x) => x.id === S.chatActive);
    if (!c && create) {
      c = { id: Date.now(), title: "New chat", messages: [], reasoning: "", temperature: "", maxTokens: "", model: S.chatModel || "" };
      S.chats.unshift(c);
      S.chats.length = Math.min(S.chats.length, 50);
      S.chatActive = c.id;
    }
    return c;
  },
  hint() {
    if (!this.c) return;
    const s = S.snap;
    const phase = s?.server.phase;
    let t = "";
    const current = this.current(false);
    const cloud = current ? current.model : S.chatModel;
    if (cloud) t = `The messages of this chat go to ${cloudName(cloud)}.`;
    else if (s && !["ready", "external"].includes(phase)) t = s.remote ? "The remote server does not answer." : phase === "starting" ? "The model is loading." : "The server starts when you send a message.";
    if (this.search.startsWith("answers:")) {
      const count = Number(this.search.split(":")[1]) + 1;
      t = `Next reply: up to ${count} requests${cloud ? " to " + cloudName(cloud) + " (billed separately)" : ""}, including selection. Max applies per request.`;
    } else if (this.search.startsWith("tokens:")) {
      t = "Next reply: greedy lookahead on a Tachyon MLX server. Overrides Temp.";
    }
    if (Voice.talking("chat")) t = "Voice conversation with OpenAI: your voice goes there, and the chat so far.";
    this.c.setHint(t);
    this.c.setBusy(!!S.chatBusy);
  },
  // A voice conversation in this chat: both sides' words land in the chat as
  // they are said.
  talkOptions() {
    const c = this.current(true);
    const heard = new Map();
    const said = new Map();
    let at = -1;
    this.renderAll();
    return {
      instructions: window.Realtime.context(c.messages, 6000, SCREEN ? `You are talking with the user by voice. Answer briefly and naturally, in the language the user speaks. ${TACHY_LINE}` : undefined),
      tools: SCREEN ? [ASK_TACHY] : [],
      call: (name, args) => (name === "ask_tachy" ? askTachy(args) : "There is no such function."),
      on: (ev) => {
        if (ev.kind === "turn") at = c.messages.length;
        else if (ev.kind === "you" || ev.kind === "reply") {
          const map = ev.kind === "you" ? heard : said;
          let m = map.get(ev.id);
          if (!m) {
            if (!ev.text) return;
            m = { role: ev.kind === "you" ? "user" : "assistant", content: "", reasoning: "" };
            map.set(ev.id, m);
            // The words of a turn can come after the answer to it has begun.
            if (ev.kind === "you" && at >= 0 && at < c.messages.length) c.messages.splice(at, 0, m);
            else c.messages.push(m);
            if (ev.kind === "you") at = -1;
          }
          m.content = ev.text;
          if (ev.done && m.role === "user" && c.title === "New chat") c.title = ev.text.replace(/\s+/g, " ").slice(0, 48) || c.title;
          if (S.page === "chat") this.schedule();
          if (ev.done) this.save();
        } else if (ev.kind === "closed") { if (S.page === "chat") this.renderAll(); this.save(); }
        this.hint();
      },
    };
  },
  /* The model list: this server (or the remote one), then the cloud models
     picked in Settings. A model that is no longer picked stays in the list. */
  models(model) {
    const list = [["", S.snap?.remote ? "Remote server" : "Tachyon server"], ...(S.cloudModels || []).map((m) => [m.id, m.name])];
    if (model && !list.some(([v]) => v === model)) list.push([model, `${model} (no longer picked)`]);
    return list;
  },
  /* The levels a cloud model takes as its provider lists them (`src/cloud.rs`
     LEVELS); a server's and an unlisted model's, the usual ones. */
  levels(model) {
    const NAMES = { off: "Off", on: "On", minimal: "Minimal", low: "Low", medium: "Medium", high: "High", xhigh: "Extra high", max: "Max" };
    const levels = (S.cloudModels || []).find((m) => m.id === model)?.levels;
    return levels
      ? [["", "Provider default"], ...levels.map((l) => [l === "off" ? "none" : l, NAMES[l] || l])]
      : [["", "Server default"], ["none", "Off"], ["low", "Low"], ["medium", "Medium"], ["high", "High"]];
  },
  renderAll() {
    morph($("#chat-items"), S.chats.map((c) => `<div class="chat-item ${c.id === S.chatActive ? "active" : ""}" data-key="${esc(c.id)}"><button class="chat-item-main" data-act="chat-open" data-id="${esc(c.id)}"><span class="chat-item-title">${esc(c.title)}</span></button><button class="chat-item-x" data-act="chat-del" data-id="${esc(c.id)}" title="Delete this chat" aria-label="Delete this chat">&times;</button></div>`).join("") || `<div class="small faint chat-none">No chats yet.${S.prefs?.chat_save ? "" : " They stay in memory; turn on saving in Settings to keep them."}</div>`);
    const c = this.current(false);
    // Before the first message the choice is the next chat's model.
    const model = c ? c.model : S.chatModel;
    $("#chat-title").textContent = c ? c.title : "New chat";
    $("#chat-menu-btn").disabled = !c;
    if (!c) this.menu.show(false);
    this.menu.set(this.menuGroups(c, model));
    const models = this.models(model);
    const levels = this.levels(model);
    const level = c ? c.reasoning : "";
    this.c.setPill([models.find(([v]) => v === (model || ""))?.[1] || "Model", level && levels.find(([v]) => v === level)?.[1]].filter(Boolean).join(" · "), false);
    this.c.setPop([
      { id: "model", name: "Model", layout: "list", value: model || "", options: [...models.map(([value, name]) => ({ value, name })), CLOUD_ENTRY] },
      { id: "reasoning", name: "Thinking", value: level, options: levels.map(([value, name]) => ({ value, name })) },
    ]);
    this.renderLog();
    this.hint();
  },
  /* The chat's less common settings, in the menu of its header. */
  menuGroups(c, model) {
    const widths = (kind, label) => [2, 4, 8].map((n) => ({ value: `${kind}:${n}`, name: `${label} x${n}` }));
    return [
      { id: "temperature", type: "number", name: "Temperature", placeholder: "auto", step: 0.1, min: 0, max: 2, value: c ? c.temperature : "" },
      { id: "maxTokens", type: "number", name: "Max tokens", placeholder: "none", step: 64, min: 0, value: c ? c.maxTokens : "" },
      { id: "search", name: "Search for the next reply", value: this.search, options: [{ value: "", name: "Off" }, ...widths("answers", "Answers"), ...(model ? [] : widths("tokens", "Tokens"))] },
      { id: "delete", type: "action", text: "Delete this chat", danger: true },
    ];
  },
  menuOpt(id, v) {
    const c = this.current(false);
    if (id === "search") { this.search = v; this.hint(); return; }
    if (!c) return;
    if (id === "delete") { this.menu.show(false); this.remove(c); return; }
    c[id] = String(v).trim();
    this.save();
  },
  composerOpt(id, v) {
    if (id === "model") {
      if (v === CLOUD_PICK) { this.c.pop.show(false); go("prefs"); return; }
      this.search = "";
      const c = this.current(false);
      if (c) c.model = v;
      S.chatModel = v;
    } else {
      this.current(true).reasoning = v;
    }
    this.renderAll();
    this.save();
  },
  renderLog() {
    const c = this.current(false);
    const log = $("#chat-log");
    const switched = this.shown !== c;
    if (switched && this.shown) scrolls.set(this.shown, this.pin.save());
    this.shown = c;
    if (!c || !c.messages.length) {
      morph(log, this.emptyHtml(c ? c.model : S.chatModel));
      if (switched) this.pin.stick();
      return;
    }
    const last = c.messages[c.messages.length - 1];
    window.chatCore.paintMessages(log, c.messages, !!last.pending);
    if (switched) this.pin.restore(scrolls.get(c));
    else this.pin.after();
  },
  emptyHtml(model) {
    if (this.noModel) {
      return window.chatCore.emptyHtml({
        hello: "Set up a model to start",
        sub: "Tachyon runs a model on this computer. Download one on the Models page, or add a cloud model with your own key in Settings.",
        actions: [{ act: "go-models", text: "Open Models", primary: true }, { act: "go-settings", text: "Settings" }],
      });
    }
    return window.chatCore.emptyHtml({
      hello: "What can I help with?",
      sub: model ? `Ask ${cloudName(model)}. The chat's messages go to that provider.` : `Ask the model running in tachyon. Nothing leaves this computer${S.snap?.remote ? " except to your remote server" : ""}.`,
      say: EXAMPLES,
    });
  },
  schedule() {
    if (this.frame) return;
    this.frame = requestAnimationFrame(() => { this.frame = 0; if (S.page === "chat") { this.renderLog(); this.hint(); } });
  },
  save() {
    clearTimeout(this.saveTimer);
    this.saveTimer = setTimeout(() => invoke("chats_store", { chats: S.chats.map((c) => ({ ...c, messages: c.messages.filter((m) => !m.pending) })) }).catch(() => {}), 800);
  },
  async remove(c) {
    if (c.messages.length && !(await ask({ title: "Delete this chat?", body: esc(c.title), ok: "Delete", danger: true }))) return;
    if (S.chatBusy?.chat === c.id) await invoke("chat_stop", { id: S.chatBusy.id });
    S.chats = S.chats.filter((x) => x !== c);
    if (S.chatActive === c.id) S.chatActive = S.chats[0]?.id ?? null;
    this.search = "";
    this.renderAll();
    this.save();
  },
  async send(c, text) {
    const search = this.search || null;
    this.search = "";
    if (text) {
      c.messages.push({ role: "user", content: text });
      if (c.title === "New chat") c.title = text.replace(/\s+/g, " ").slice(0, 48);
    }
    const msg = { role: "assistant", content: "", reasoning: "", pending: true, status: "" };
    c.messages.push(msg);
    const id = Date.now();
    S.chatBusy = { id, chat: c.id };
    this.renderAll();
    this.pin.stick();
    const history = c.messages.filter((m) => m !== msg && !m.error).map((m) => ({ role: m.role, content: m.role === "assistant" ? splitThink(m.content).answer : m.content }));
    const done = () => { msg.pending = false; if (S.chatBusy?.id === id) S.chatBusy = null; };
    try {
      await chatStream({
        id,
        messages: history,
        temperature: c.temperature === "" ? null : Number(c.temperature),
        max_tokens: c.maxTokens === "" ? null : Number(c.maxTokens),
        reasoning: c.reasoning || null,
        model: c.model || null,
        search,
      }, (ev) => {
        if (ev.kind === "status") msg.status = ev.text;
        else if (ev.kind === "search") msg.search = ev.report;
        else if (ev.kind === "delta") window.chatCore.delta(msg, ev.content, ev.reasoning);
        else if (ev.kind === "done") { msg.stats = ev; done(); }
        else if (ev.kind === "error") { msg.error = ev.message; done(); }
        this.schedule();
      });
    } catch (e) {
      msg.error = errText(e);
    }
    done();
    if (S.page === "chat") this.renderAll();
    this.save();
  },
};
chatPage.el.addEventListener("click", async (e) => {
  const say = e.target.closest("[data-say]");
  if (say) { chatPage.send(chatPage.current(true), say.dataset.say); return; }
  const b = e.target.closest("[data-act]");
  if (!b) return;
  const c = chatPage.current(false);
  switch (b.dataset.act) {
    case "chat-new":
      chatPage.search = "";
      S.chatActive = null;
      chatPage.current(true);
      chatPage.renderAll();
      chatPage.c.focus();
      break;
    case "chat-open":
      chatPage.search = "";
      S.chatActive = Number(b.dataset.id);
      chatPage.renderAll();
      break;
    case "chat-del": {
      const x = S.chats.find((k) => k.id === Number(b.dataset.id));
      if (x) chatPage.remove(x);
      break;
    }
    case "chat-menu": chatPage.menu.show(!chatPage.menu.open); break;
    case "go-models": go("models"); break;
    case "go-settings": go("prefs"); break;
    case "copy-code": copy(b.closest(".md-code").querySelector("pre").textContent); break;
    case "msg-copy": copy(splitThink(c.messages[Number(b.dataset.i)].content).answer); break;
    case "msg-again":
      if (S.chatBusy) return;
      if (c.messages[c.messages.length - 1]?.role === "assistant") c.messages.pop();
      chatPage.send(c, null);
      break;
  }
});

// The cloud models picked in Settings (`src/cloud.rs`), for the chat's model list.
async function cloudModels(fresh) {
  if (S.cloudModels && !fresh) return S.cloudModels;
  try {
    const v = await invoke("cloud_state");
    Voice.refresh(v);
    S.cloudModels = v.providers.flatMap((p) => p.models.map((m) => ({ id: `cloud:${p.id}/${m.id}`, name: `${m.name} (${p.name})`, levels: m.levels })));
  } catch { S.cloudModels = []; }
  return S.cloudModels;
}

function cloudName(id) {
  return (S.cloudModels || []).find((m) => m.id === id)?.name || id;
}

/* ---------- logs page ---------- */
const logsPage = {
  el: $("#page-logs"),
  pre: null,
  show() {
    if (!this.pre) {
      this.el.innerHTML = `<div class="row"><span class="muted small">Output of the server this app started. The last 4000 lines are kept.</span><span class="spacer"></span>
        <button class="btn ghost" data-act="diagnostics" title="App and engine versions, OS and chip, backend, the active profile without tokens, and the last 200 log lines. Read it before pasting a bug report.">${ICON.copy} Copy diagnostics</button><button class="btn ghost" data-act="copy">${ICON.copy} Copy</button><button class="btn ghost" data-act="clear">Clear</button></div>
        <pre class="log selectable mono" id="log" data-empty="No output yet. Start the server to see its log."></pre>`;
      this.pre = $("#log", this.el);
      this.el.addEventListener("click", async (e) => {
        const b = e.target.closest("[data-act]");
        if (!b) return;
        if (b.dataset.act === "copy") copy(S.logLines.map((l) => l.text).join("\n"));
        if (b.dataset.act === "diagnostics") {
          try { await copy(await invoke("diagnostics")); } catch (e) { toast(errText(e), { kind: "error", timeout: 9000 }); }
        }
        if (b.dataset.act === "clear") { S.logLines = []; this.pre.textContent = ""; }
      });
    }
    this.tick();
  },
  async tick() {
    let chunk;
    try { chunk = await invoke("logs", { since: S.logsNext }); } catch { return; }
    if (!chunk.lines.length) return;
    S.logsNext = chunk.next;
    const atBottom = this.pre.scrollTop + this.pre.clientHeight >= this.pre.scrollHeight - 24;
    const frag = document.createDocumentFragment();
    for (const l of chunk.lines) {
      S.logLines.push(l);
      const div = document.createElement("div");
      div.textContent = l.text;
      if (l.text.startsWith("$ ")) div.className = "c";
      else if (/error|panic|failed|fatal/i.test(l.text)) div.className = "e";
      frag.appendChild(div);
    }
    this.pre.appendChild(frag);
    while (S.logLines.length > 4000) { S.logLines.shift(); this.pre.firstChild?.remove(); }
    if (atBottom) this.pre.scrollTop = this.pre.scrollHeight;
  },
};

/* ---------- preferences page ---------- */
const prefsPage = {
  el: $("#page-prefs"),
  async show() {
    const p = (S.prefs = await invoke("prefs_get"));
    const row = (label, help, control) => `<div class="pref"><div><div>${label}</div><div class="help">${help}</div></div><div>${control}</div></div>`;
    const sw = (name, on) => `<label class="switch"><input type="checkbox" name="${name}" ${on ? "checked" : ""}><span></span></label>`;
    const text = (name, value, ph, type = "text") => `<input type="${type}" name="${name}" style="width:100%" value="${esc(value)}" placeholder="${esc(ph)}" spellcheck="false" autocomplete="off">`;
    const select = (name, value, opts) => `<select name="${name}">${opts.map(([v, l]) => `<option value="${v}" ${String(value) === String(v) ? "selected" : ""}>${l}</option>`).join("")}</select>`;
    this.el.innerHTML = `<form class="stack" id="prefs-form">
      <div class="card"><h3>Server</h3>
        ${row("tachyon-cli", "The server binary. Empty: found next to this app, in a target/release build or on PATH.", text("binary", p.binary, p.binary_resolved || "not found"))}
        ${row("Start with Tachyon", "Starts the server when the app starts.", sw("start_server_on_launch", p.start_server_on_launch))}
        ${row("Start on the first request", `Tachyon listens at the server's address and loads the model when a request needs it; with Stop when idle it unloads again.${p.on_demand_error ? ` <span style="color:var(--signal-err)">${esc(p.on_demand_error)}</span>` : ""}`, sw("on_demand", p.on_demand))}
        ${row("Stop when idle", "Frees the model's memory after a stretch without requests. The chat, agent launches and, with Start on the first request, any request start it again.", select("idle_stop_min", p.idle_stop_min, [[0, "Never"], [15, "After 15 min"], [30, "After 30 min"], [60, "After 1 hour"], [120, "After 2 hours"], [240, "After 4 hours"]]))}
        ${row("Memory guard", "Watches swap while the server runs: swap growing by gigabytes a minute comes before a stalled computer.", select("memory_guard", p.memory_guard, [["warn", "Warn me"], ["stop", "Warn and stop the server"], ["off", "Off"]]))}
        ${row("Stop the server on quit", "Quitting the app stops a server it started.", sw("stop_on_quit", p.stop_on_quit))}
      </div>
      <div class="card"><h3>App</h3>
        ${row("Open at login", "Starts in the menu bar with the window hidden.", `<label class="switch"><input type="checkbox" id="login" ${p.launch_at_login ? "checked" : ""}><span></span></label>`)}
        ${row("Quick prompt shortcut", "Opens a small prompt over any app; Enter on the answer copies it. For example CmdOrCtrl+Shift+Space or Alt+Space. Empty turns it off.", text("quick_shortcut", p.quick_shortcut, "off"))}
        ${row("Keep chats", "Saves chats in the app data folder. Off: they last until Tachyon quits.", sw("chat_save", p.chat_save))}
        ${row("Screen control", "Lets Tachy see this Mac's screen, click, type and open apps, and lets the mac-mcp helper serve those tools to a coding agent Tachyon started. Off: the screen tools refuse. A tool call that follows text from the screen, the web or a voice request asks before it opens an app or types.", sw("screen_control", p.screen_control))}
      </div>
      <div class="card"><h3>Models</h3>
        ${row("Models folder", "Where downloads go; each model gets its own folder.", text("models_dir", p.models_dir, p.models_dir_resolved))}
        ${row("Hugging Face token", p.hf_token_source === "environment" ? "Found in HF_TOKEN or the Hugging Face CLI login." : "Needed for gated or private repos. Stored in this app's config file, readable only by you.", text("hf_token", "", p.hf_token_set ? "set" : "not set", "password"))}
        ${row("Hugging Face endpoint", "A mirror, if you use one.", text("hf_endpoint", p.hf_endpoint, "https://huggingface.co"))}
      </div>
      <div class="card"><h3>Remote server</h3>
        ${row("Address", "Use a tachyon server on another computer, for example a Mac on your network. Empty: run it on this computer.", `<div class="row">${text("remote_url", p.remote_url, "this computer")}<button type="button" class="btn" data-act="find">Find</button></div>`)}
        ${row("Token", "The token of a computer that shares its server from Tachyon.", `<div class="row">${text("remote_token", "", p.remote_token_set ? "set" : "not set", "password")}${p.remote_token_set ? `<button type="button" class="btn ghost" data-act="token-clear">Clear</button>` : ""}</div>`)}
        <div id="found" class="stack"></div>
      </div>
      <div class="row"><span class="small faint mono selectable">${esc(p.config_path)}</span><span class="spacer"></span>
        <button type="button" class="btn ghost danger" data-act="quit">Quit Tachyon</button>
        <button class="btn primary">Save</button></div>
    </form>
    <div class="card stack"><h3>Cloud models</h3><div id="cloud-card" class="stack"></div></div>
    <div class="card stack" id="voice-card"></div>
    <div class="card stack" id="share-card"></div>
    <div class="card stack" id="access-card" hidden></div>
    <div class="card stack" id="engine-card"></div>
    <div class="card stack" id="update-card"></div>`;
    window.CloudUI.mount($("#cloud-card"), {
      invoke,
      say: (text, bad) => toast(text, { kind: bad ? "error" : "info" }),
      open: (url) => run(() => invoke("open_url", { url })),
      changed: () => cloudModels(true),
    });
    this.probeTries = 0;
    this.voices();
    this.share();
    this.access();
    this.engine();
    this.updates();
  },
  // Tachy's ears and voice: models that run on this computer, downloaded here.
  async voices() {
    let v;
    try { v = await invoke("voice_state"); } catch { return; }
    const mb = (b) => `${Math.round(b / 1e6)} MB`;
    const row = (x) => {
      const dl = this.voiceDl?.id === x.id ? this.voiceDl : null;
      const state = dl ? `${Math.floor((100 * dl.have) / Math.max(dl.total, 1))}% of ${mb(x.bytes)}`
        : x.present ? (x.chosen ? "In use" : "Downloaded") : x.have ? `Paused, ${mb(x.have)} of ${mb(x.bytes)}` : mb(x.bytes);
      const listen = x.sample ? `<button type="button" class="btn ghost" data-act="voice-listen" data-id="${x.id}">${this.playing === x.id ? "Stop" : "Listen"}</button>` : "";
      const acts = listen + (dl ? `<button type="button" class="btn ghost" data-act="voice-cancel">Pause</button>`
        : x.present ? `${x.chosen ? "" : `<button type="button" class="btn" data-act="voice-use" data-id="${x.id}" data-kind="${x.kind}">Use</button>`}
            <button type="button" class="btn ghost danger" data-act="voice-delete" data-id="${x.id}">Delete</button>`
        : `<button type="button" class="btn" data-act="voice-get" data-id="${x.id}" ${this.voiceDl || x.downloading ? "disabled" : ""}>Download</button>`);
      return `<div class="row small"><div style="min-width:0"><b>${esc(x.name)}</b> <span class="faint">${esc(x.langs)} · ${esc(x.license)}</span>
          <div class="muted">${esc(x.about)}</div></div><span class="spacer"></span><span class="muted mono">${state}</span>${acts}</div>`;
    };
    const kind = (k) => v.voices.filter((x) => x.kind === k).map(row).join("");
    const speakNone = !v.voices.some((x) => x.kind === "speak" && x.chosen);
    morph($("#voice-card"), `<div class="row"><h3>Voice</h3><span class="spacer"></span>${v.free != null ? `<span class="small muted">${mb(v.free)} free</span>` : ""}</div>
      <div class="small muted">Tachy hears you with a listening model and answers with a speaking one; both run on this computer. Show Tachy from the menu bar icon.</div>
      <div class="small muted">Listening</div>${kind("listen")}
      <div class="small muted">Speaking${speakNone ? ": the system voice now" : ""}</div>${kind("speak")}
      ${speakNone ? "" : `<div class="row small"><span class="spacer"></span><button type="button" class="btn ghost" data-act="voice-system">Use the system voice</button></div>`}`);
  },
  // A voice's sound (`voice_sample`): its recording, or a phrase it reads.
  async listen(id) {
    const was = this.playing;
    if (this.audio) { this.audio.pause(); URL.revokeObjectURL(this.audio.src); this.audio = null; }
    this.playing = "";
    if (was !== id) {
      this.playing = id;
      this.voices();
      try {
        const bytes = new Uint8Array(await invoke("voice_sample", { id }));
        const a = new Audio(URL.createObjectURL(new Blob([bytes], { type: bytes[0] === 0x52 ? "audio/wav" : "audio/mpeg" })));
        this.audio = a;
        a.onended = () => { if (this.audio === a) { URL.revokeObjectURL(a.src); this.audio = null; this.playing = ""; this.voices(); } };
        await a.play();
      } catch (err) { this.playing = ""; toast(errText(err), { kind: "error" }); }
    }
    this.voices();
  },
  async voiceGet(id) {
    const ch = new window.__TAURI__.core.Channel();
    this.voiceDl = { id, have: 0, total: 1 };
    let last = 0;
    ch.onmessage = (p) => {
      this.voiceDl = { id, have: p.have, total: p.total };
      if (Date.now() - last > 400) { last = Date.now(); this.voices(); }
    };
    try { await invoke("voice_download", { id, onEvent: ch }); toast("Downloaded."); }
    catch (err) { toast(errText(err), { kind: "error" }); }
    this.voiceDl = null;
    this.voices();
  },
  // Screen control: the Accessibility and Screen Recording grants of the app
  // that runs it. macOS lists an app there only after it asked, so Allow asks.
  async access() {
    clearTimeout(this.accessTimer);
    let a;
    try { a = await invoke("screen_access"); } catch { return; }
    const card = $("#access-card");
    card.hidden = !a.supported;
    if (!a.supported) return;
    const line = (name, why, on, act) => `<div class="row small"><div style="min-width:0"><b>${name}</b><div class="muted">${why}</div></div><span class="spacer"></span>${on ? `<span class="chip ok">Allowed</span>` : `<button type="button" class="btn" data-act="${act}">Allow</button>`}</div>`;
    morph(card, `<h3>Screen control</h3>
      <div class="small muted">Lets an agent see and operate other apps on this Mac. macOS gives these permissions to the app that runs the agent: Tachyon, or the terminal or agent app that started <span class="mono">mac-mcp</span>. After an update that changed Tachyon's signature, turn Tachyon off and on again in the list, or reset it with <span class="mono">tccutil reset Accessibility me.getjump.tachyon</span>.</div>
      ${line("Accessibility", "Reads windows, clicks and types in them.", a.accessibility, "access-accessibility")}
      ${line("Screen Recording", "Takes the screenshot a cloud model looks at. Applies after Tachyon is reopened.", a.screen_recording, "access-screen")}`);
    if (S.page === "prefs" && !(a.accessibility && a.screen_recording)) this.accessTimer = setTimeout(() => this.access(), 2000);
  },
  async engine() {
    let e;
    try { e = await invoke("engine_get"); } catch { return; }
    const pr = e.progress;
    const busy = ["downloading", "checking", "unpacking"].includes(pr.phase);
    const mb = (n) => `${Math.round(n / 1048576)} MB`;
    // What the CLI's probe said (the snapshot has it): a build older than the
    // app starts nothing, and the path is the user's to change.
    const sn = S.snap;
    const ver = sn?.cli_api != null ? ` <span class="faint">build ${esc(sn.cli_build || "unknown")}, API ${sn.cli_api}</span>` : "";
    const state = busy
      ? `${pr.phase === "downloading" ? `Downloading ${mb(pr.done)}${pr.total ? ` of ${mb(pr.total)}` : ""}` : pr.phase === "checking" ? "Checking the signature" : "Unpacking"}...`
      : e.cli ? `<span class="mono selectable">${esc(e.cli)}</span>${ver}` : "No tachyon-cli found on this computer.";
    const own = e.managed_version;
    const stale = !busy && e.cli ? sn?.cli_stale : null;
    const useOwn = stale && e.managed && e.managed !== e.cli;
    const action = !e.available || busy ? ""
      : !e.cli ? `Install engine ${esc(e.version)}`
      : own && own !== e.version ? `Update engine to ${esc(e.version)}`
      : stale && !e.managed ? `Install engine ${esc(e.version)}` : "";
    morph($("#engine-card"), `<div class="row"><h3>Engine</h3><span class="spacer"></span>
        ${useOwn ? `<button class="btn primary" data-act="engine-use" data-path="${esc(e.managed)}">Use the installed engine</button>` : ""}
        ${action ? `<button class="btn ${useOwn ? "" : "primary"}" data-act="engine-install">${action}</button>` : ""}</div>
      <div class="small muted">${state}</div>
      ${stale ? `<div class="small" style="color:var(--signal-err)">${esc(stale)}</div>` : ""}
      ${pr.phase === "failed" && pr.error ? `<div class="small" style="color:var(--signal-err)">${esc(pr.error)}</div>` : ""}
      ${!e.cli && !e.available ? `<div class="small muted">Install tachyon-cli from the release page or with the install script, or set its path above.</div>` : ""}`);
    clearTimeout(this.engineTimer);
    if (busy) this.engineTimer = setTimeout(() => this.engine(), 1000);
    // The first probe of a binary runs in the background; look again for it.
    else if (S.page === "prefs" && sn?.cli_found && sn.cli_api == null && !sn.cli_stale && this.probeTries++ < 6) this.engineTimer = setTimeout(() => this.engine(), 1500);
  },
  async share() {
    let sh;
    try { sh = await invoke("share_get"); } catch { return; }
    S.share = sh;
    const body = sh.remote ? `<div class="small muted">This app uses a remote server; sharing is for a server on this computer.</div>`
      : !sh.on ? `<div class="small muted">Lets other computers on your network use this server, with a token as the API key. The server itself stays on loopback; Tachyon checks the token and passes requests on. Other Tachyon apps find it with Find.</div>`
      : `<div class="share">
          <div class="stack">
            ${sh.error ? `<div class="small" style="color:var(--signal-err)">${esc(sh.error)}</div>` : ""}
            <div class="small muted">Base URL</div>
            <div class="row"><span class="mono selectable">${esc(sh.url || "no network address")}</span><button class="btn icon ghost" data-act="share-copy-url" title="Copy">${ICON.copy}</button></div>
            <div class="small muted">API key</div>
            <div class="row"><span class="mono selectable">${esc(sh.token.slice(0, 6))}...${esc(sh.token.slice(-4))}</span><button class="btn icon ghost" data-act="share-copy-token" title="Copy">${ICON.copy}</button><button class="btn ghost" data-act="share-new">New token</button></div>
            <div class="small muted">Phone</div>
            <div class="row"><span class="small">Scan the code with a phone camera, or copy the link.</span><button class="btn icon ghost" data-act="share-copy-phone" title="Copy the phone link (it holds the token)">${ICON.copy}</button></div>
            <div class="row small"><label class="switch"><input type="checkbox" id="share-agents" ${sh.agents ? "checked" : ""}><span></span></label><span>Coding agents: a second token, not the share token in the QR code, can run omp or Claude Code here, in the Agents working folder, from the phone app or page. Other client tokens cannot. The share is plain HTTP: use it on a network you trust, or over Tailscale.</span></div>
            ${sh.agents && sh.agent_token ? `<div class="small muted">Agent token</div>
            <div class="row"><span class="mono selectable">${esc(sh.agent_token.slice(0, 6))}...${esc(sh.agent_token.slice(-4))}</span><button class="btn icon ghost" data-act="share-copy-agent" title="Copy">${ICON.copy}</button><span class="small muted">To run agents from the phone, connect it with this token instead of the share token; the QR link stays chat-only.</span></div>` : ""}
            <div class="row small muted">Port <input type="number" id="share-port" min="1024" max="65535" value="${sh.port}" style="width:90px"><button class="btn ghost" data-act="share-port">Apply</button></div>
          </div>
          ${sh.qr ? `<div class="qr" title="Opens the phone page with the token">${sh.qr}</div>` : ""}
        </div>`;
    morph($("#share-card"), `<div class="row"><h3>Share on the network</h3>${sh.running ? `<span class="chip ok">On</span>` : ""}<span class="spacer"></span>
      <label class="switch"><input type="checkbox" id="share-on" ${sh.on ? "checked" : ""} ${sh.remote ? "disabled" : ""}><span></span></label></div>${body}`);
  },
  async updates(result) {
    const p = S.prefs;
    const u = result || S.snap?.update;
    morph($("#update-card"), `<div class="row"><h3>Updates</h3><span class="spacer"></span>
        ${p.releases ? `<label class="row small muted">Check daily <span class="switch"><input type="checkbox" id="update-daily" ${p.update_check ? "checked" : ""}><span></span></span></label>
        <button class="btn" data-act="update-now">Check now</button>` : ""}</div>
      <div class="small muted">${p.releases ? (u ? esc(u.message) : `Tachyon ${esc(S.snap?.version || "")}. Releases come from ${esc(p.releases)}.`) : "This build has no release channel."}</div>
      ${u?.newer ? `${u.notes ? `<pre class="cmd selectable">${esc(u.notes)}</pre>` : ""}<div class="row"><span class="spacer"></span>${u.installable
        ? `<button class="btn ghost" data-act="update-open">Release page</button><button class="btn primary" data-act="update-install">Install and restart</button>`
        : `<button class="btn primary" data-act="update-open">Open the release page</button>`}</div>` : ""}`);
    this.updateResult = u;
  },
};
prefsPage.el.addEventListener("submit", async (e) => {
  e.preventDefault();
  const f = e.target;
  const prefs = {
    binary: f.binary.value, models_dir: f.models_dir.value, hf_endpoint: f.hf_endpoint.value, remote_url: f.remote_url.value,
    stop_on_quit: f.stop_on_quit.checked, start_server_on_launch: f.start_server_on_launch.checked,
    idle_stop_min: Number(f.idle_stop_min.value), memory_guard: f.memory_guard.value, on_demand: f.on_demand.checked,
    quick_shortcut: f.quick_shortcut.value, chat_save: f.chat_save.checked,
    screen_control: f.screen_control.checked,
  };
  if (f.hf_token.value) prefs.hf_token = f.hf_token.value;
  if (f.remote_token.value) prefs.remote_token = f.remote_token.value;
  const ok = await run(() => invoke("prefs_set", { prefs }).then(() => true), "Saved.");
  if (ok) prefsPage.show();
});
prefsPage.el.addEventListener("change", async (e) => {
  const t = e.target;
  if (t.id === "login") { await run(() => invoke("autostart_set", { on: t.checked })); return prefsPage.show(); }
  if (t.id === "share-on") { await run(() => invoke("share_set", { on: t.checked, port: S.share.port, newToken: false })); return prefsPage.share(); }
  if (t.id === "share-agents") { await run(() => invoke("share_set", { on: S.share.on, port: S.share.port, newToken: false, agents: t.checked })); return prefsPage.share(); }
  if (t.id === "update-daily") { await run(() => invoke("prefs_set", { prefs: { update_check: t.checked } })); S.prefs.update_check = t.checked; }
});
prefsPage.el.addEventListener("click", async (e) => {
  const b = e.target.closest("[data-act]");
  if (!b || b.disabled) return;
  const sh = S.share;
  switch (b.dataset.act) {
    case "quit": return invoke("quit");
    case "voice-get": return prefsPage.voiceGet(b.dataset.id);
    case "voice-listen": return prefsPage.listen(b.dataset.id);
    case "voice-cancel": await run(() => invoke("voice_cancel")); return;
    case "voice-use": await run(() => invoke("voice_use", { kind: b.dataset.kind, id: b.dataset.id })); return prefsPage.voices();
    case "voice-system": await run(() => invoke("voice_use", { kind: "speak", id: null })); return prefsPage.voices();
    case "voice-delete":
      if (!(await ask({ title: "Delete this voice?", body: "Its files are removed; download it again to use it.", ok: "Delete", danger: true }))) return;
      await run(() => invoke("voice_delete", { id: b.dataset.id })); return prefsPage.voices();
    case "token-clear": await run(() => invoke("prefs_set", { prefs: { remote_token: "" } }), "Cleared."); return prefsPage.show();
    case "find": {
      const box = $("#found");
      box.innerHTML = `<div class="small muted">Looking for tachyon servers on the network...</div>`;
      let found = [];
      try { found = await invoke("share_discover"); } catch (err) { box.replaceChildren(errorText(errText(err))); return; }
      prefsPage.found = found.filter((f) => !f.own);
      box.innerHTML = prefsPage.found.map((f, i) => `<div class="row small"><b>${esc(f.name)}</b><span class="mono">${esc(f.url)}</span><span class="faint">${esc(f.model)}</span><span class="spacer"></span><button type="button" class="btn" data-act="use-found" data-i="${i}">Use</button></div>`).join("")
        || `<div class="small muted">No shared tachyon servers found. On the other computer, turn on Share on the network in Tachyon's preferences.</div>`;
      return;
    }
    case "use-found": {
      const f = prefsPage.found[Number(b.dataset.i)];
      $("#prefs-form").remote_url.value = f.url;
      $("#prefs-form").remote_token.focus();
      return toast("Paste the other computer's token, then Save.");
    }
    case "share-copy-url": return copy(sh.url || "");
    case "share-copy-token": return copy(sh.token);
    case "share-copy-agent": return copy(sh.agent_token || "");
    case "share-copy-phone": return copy(sh.phone_url || "");
    case "share-new":
      if (!(await ask({ title: "Make a new token?", body: "Clients that use the current token stop working until they get the new one; the agent token changes too.", ok: "New token" }))) return;
      await run(() => invoke("share_set", { on: true, port: sh.port, newToken: true }), "New token made.");
      return prefsPage.share();
    case "share-port":
      await run(() => invoke("share_set", { on: sh.on, port: Number($("#share-port").value), newToken: false }));
      return prefsPage.share();
    case "update-now": {
      b.disabled = true;
      const u = await run(() => invoke("update_check"));
      return prefsPage.updates(u);
    }
    case "update-open": return run(() => invoke("open_url", { url: prefsPage.updateResult.url }));
    case "update-install":
      if (!(await ask({ title: `Install ${prefsPage.updateResult.latest}?`, body: "Tachyon stops a server it started, installs the update and restarts.", ok: "Install and restart" }))) return;
      b.disabled = true;
      return run(() => invoke("update_install"));
    case "access-accessibility":
    case "access-screen":
      await run(() => invoke("screen_access_request", { which: b.dataset.act === "access-screen" ? "screen_recording" : "accessibility" }));
      return prefsPage.access();
    case "engine-use":
      await run(() => invoke("prefs_set", { prefs: { binary: b.dataset.path } }), "Using the installed engine.");
      return prefsPage.show();
    case "engine-install":
      b.disabled = true;
      setTimeout(() => prefsPage.engine(), 300);
      await run(() => invoke("engine_install"), "Engine installed.");
      return prefsPage.engine();
  }
});

const PAGES = { server: serverPage, chat: chatPage, agent: agentPage, models: modelsPage, settings: settingsPage, agents: agentsPage, logs: logsPage, prefs: prefsPage };

document.addEventListener("keydown", (e) => {
  if ((e.metaKey || e.ctrlKey) && /^[1-7]$/.test(e.key)) {
    go(ORDER[Number(e.key) - 1]);
    e.preventDefault();
  }
});
window.__TAURI__.event.listen("go", (e) => { if (PAGES[e.payload]) go(e.payload); });
document.addEventListener("visibilitychange", () => { if (!document.hidden) tick(); });
setInterval(() => { if (!document.hidden) tick(); }, 1000);
go("chat");
tick();
