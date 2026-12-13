"use strict";

const invoke = (cmd, args) => window.__TAURI__.core.invoke(cmd, args);
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const gb = (b) => `${(b / 1e9).toFixed(b >= 1e11 ? 0 : 1)} GB`;
const bytes = (b) => (b >= 1e9 ? gb(b) : b >= 1e6 ? `${Math.round(b / 1e6)} MB` : `${Math.round(b / 1e3)} KB`);
const dur = (s) => (s < 60 ? `${s} s` : s < 3600 ? `${Math.floor(s / 60)} min` : `${Math.floor(s / 3600)} h ${Math.floor((s % 3600) / 60)} min`);
const errText = (e) => (typeof e === "string" ? e : e?.message || JSON.stringify(e));

if (/Mac/.test(navigator.platform || navigator.userAgent)) document.documentElement.classList.add("mac");

const S = {
  page: "server",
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
  localToasts: [],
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

/* ---------- small DOM morph: keeps nodes, focus and clicks stable ---------- */
function morph(el, html) {
  const t = document.createElement("template");
  t.innerHTML = html;
  morphChildren(el, t.content);
}
function morphChildren(a, b) {
  const an = [...a.childNodes];
  const bn = [...b.childNodes];
  bn.forEach((y, i) => {
    const x = an[i];
    if (!x) return a.appendChild(y);
    const same = x.nodeType === y.nodeType && x.nodeName === y.nodeName && (x.nodeType !== 1 || x.getAttribute("data-key") === y.getAttribute("data-key"));
    if (!same) return a.replaceChild(y, x);
    if (x.nodeType !== 1) {
      if (x.nodeValue !== y.nodeValue) x.nodeValue = y.nodeValue;
      return;
    }
    for (const at of [...x.attributes]) if (!y.hasAttribute(at.name) && !(at.name === "open" && x.tagName === "DETAILS")) x.removeAttribute(at.name);
    for (const at of [...y.attributes]) if (x.getAttribute(at.name) !== at.value) x.setAttribute(at.name, at.value);
    morphChildren(x, y);
  });
  for (let i = an.length - 1; i >= bn.length; i--) a.removeChild(an[i]);
}

/* ---------- toasts, dialogs, clipboard ---------- */
function toast(level, text, ms = 5000) {
  const id = `l${Date.now()}${Math.random()}`;
  S.localToasts.push({ id, level, text });
  renderToasts();
  if (ms) setTimeout(() => { S.localToasts = S.localToasts.filter((t) => t.id !== id); renderToasts(); }, ms);
}
function renderToasts() {
  const notices = S.snap?.notices || [];
  for (const n of notices) {
    if (n.level === "info" && !n.action && !S.seenNotices.has(n.id)) {
      S.seenNotices.add(n.id);
      setTimeout(() => invoke("notice_dismiss", { id: n.id }), 6000);
    }
  }
  const act = { "start-force": "Start anyway", restart: "Restart now", "stop-server": "Stop server", update: "Details" };
  const items = [
    ...notices.map((n) => ({ key: `n${n.id}`, level: n.level, text: n.text, action: n.action, id: n.id })),
    ...S.localToasts.map((t) => ({ key: t.id, level: t.level, text: t.text, local: true })),
  ];
  morph($("#toasts"), items.map((t) => `
    <div class="toast ${t.level}" data-key="${esc(t.key)}">
      <span class="dot"></span>
      <div class="body"><div class="selectable">${esc(t.text)}</div>
        ${t.action && act[t.action] ? `<div class="acts"><button class="btn primary" data-act="notice-act" data-a="${t.action}" data-id="${t.id}">${act[t.action]}</button></div>` : ""}
      </div>
      <button class="btn ghost icon" data-act="${t.local ? "toast-x" : "notice-x"}" data-id="${esc(t.local ? t.key : t.id)}" aria-label="Dismiss">x</button>
    </div>`).join(""));
}
$("#toasts").addEventListener("click", async (e) => {
  const b = e.target.closest("[data-act]");
  if (!b) return;
  const id = b.dataset.id;
  if (b.dataset.act === "toast-x") { S.localToasts = S.localToasts.filter((t) => t.key !== id && t.id !== id); renderToasts(); return; }
  await invoke("notice_dismiss", { id: Number(id) });
  if (b.dataset.act === "notice-act") {
    if (b.dataset.a === "start-force") await startServer(true);
    if (b.dataset.a === "restart") await run(() => invoke("server_restart"), "Restarting the server.");
    if (b.dataset.a === "stop-server") await run(() => invoke("server_stop"));
    if (b.dataset.a === "update") go("prefs");
  }
  tick();
});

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
  toast("info", "Copied.", 1500);
}

async function run(fn, ok) {
  try {
    const r = await fn();
    const msg = typeof ok === "function" ? ok(r) : ok;
    if (msg) toast("info", msg);
    return r;
  } catch (e) {
    toast("error", errText(e), 9000);
    return undefined;
  } finally {
    tick();
  }
}

/* ---------- chrome ---------- */
const TITLES = { server: "Server", chat: "Chat", agent: "Agent", models: "Models", settings: "Settings", agents: "Agents", logs: "Log", prefs: "Preferences" };
const ORDER = ["server", "chat", "agent", "models", "settings", "agents", "logs"];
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
  else if (!s.cli_found && s.engine_installable) msg = `The engine is not installed. <a data-act="banner-engine">Install engine ${esc(s.version)}</a>, or set the path to an existing tachyon-cli in Preferences.`;
  else if (!s.cli_found) msg = `tachyon-cli was not found${s.cli ? ` at ${esc(s.cli)}` : ""}. Build it with <code>cargo build --release -p tachyon-cli</code> or set its path in Preferences.`;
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
    toast("error", errText(e), 10000);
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
  if (!h || h.length < 2 || !total) return "";
  const t0 = h[0].t, span = Math.max(60, h[h.length - 1].t - t0);
  const swapMax = Math.max(...h.map((s) => s.swap));
  const series = [["a", (s) => s.used]];
  if (swapMax > 1e8) series.push(["b", (s) => s.swap]);
  return `${sparkChart(h, (s) => (s.t - t0) / span, total, "Memory over the last hour", series)}
    <div class="row small faint"><span>${dur(h[h.length - 1].t - t0)} ago</span><span class="spacer"></span><span><i class="legend-key a"></i>in use${swapMax > 1e8 ? ` <i class="legend-key b"></i>swap` : ""}</span></div>`;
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
  const serverBusy = s.server.owned && s.server.phase !== "stopped" && s.server.phase !== "failed";
  const button = running
    ? `<button class="btn" data-act="worker-stop" ${w.phase === "stopping" ? "disabled" : ""}>Stop</button>`
    : `<button class="btn" data-act="worker-start" ${blocked.length || serverBusy ? "disabled" : ""} title="${serverBusy ? "Stop the server first" : ""}">Share as a worker</button>`;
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
      <div class="small muted">${w.announced ? "Announced on the network: heads list it with Find in Settings, Mesh." : st.listening ? "Heads on this network reach it at the address above with the same mesh token." : "Starting the worker..."}${st.model ? ` Checkpoint <span class="mono">${esc(st.model)}</span>; a head with another one sends its layers.` : " No checkpoint here: a head sends the layers it assigns, and they are kept for the next time."}</div>
      ${st.refused ? `<div class="small" style="color:var(--signal-warn)">Turned away ${esc(st.refused)}</div>` : ""}`;
  } else {
    const cache = w.cache_bytes
      ? `<div class="row small"><span class="muted">Layers received from heads: <span class="mono">${gb(w.cache_bytes)}</span></span><span class="spacer"></span><button class="btn ghost danger" data-act="worker-forget">Forget</button></div>`
      : "";
    body = `<div class="small muted">Lends this computer to a head on another one: it holds a span of the model's layers and runs them for every token. Needs the head's mesh token; without a copy of the head's checkpoint here the head sends the layers it assigns, and they are kept for the next time. Heads find it with Find in Settings, Mesh.</div>
      ${cache}
      ${blocked.map((i) => `<div class="small" style="color:var(--signal-err)">${esc(i.message)}</div>`).join("")}
      ${blocked.length ? `<div class="row"><button class="btn ghost" data-act="settings">Open Settings, Mesh</button></div>` : ""}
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
  show() {
    invoke("profile_get").then((p) => { S.profileView = p; this.tick(); });
    this.tick();
  },
  tick() {
    const s = S.snap;
    if (!s) return;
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
          <button class="btn ghost" data-act="settings">Edit settings</button></div>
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
      if (made) { input.value = ""; await copy(made.token); toast("info", `Made a token for ${made.name} and copied it.`); }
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
    case "worker-start": await run(() => invoke("worker_start"), "Sharing this computer as a mesh worker."); return tick();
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
        <button class="btn" data-act="adopt-found" data-repo="${esc(f.repo)}" data-path="${esc(f.path)}" ${f.complete ? "" : "disabled"}>Add</button></div>`).join("")}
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
    try { found = await invoke("hub_search", { query: q }); } catch (e) { box.innerHTML = `<div class="small" style="color:var(--signal-err)">${esc(errText(e))}</div>`; return; }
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
        <button class="btn ${r.added ? "" : "primary"}" data-act="hub-add" data-i="${i}" ${r.added ? "disabled" : ""}>${r.added ? "Added" : "Add"}</button>
      </div>`;
    }).join("") || `<div class="small faint">Nothing found.</div>`);
  },
  tick() {
    if (this.tab === "mine" && Date.now() - this.timer > 1500) this.refresh();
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
            ${f.complete ? `<button class="btn" data-act="adopt" data-path="${esc(f.path)}" title="Use this folder as it is; nothing is copied">Use this copy</button>` : ""}</div>`).join("")}
        </div>
        <div class="actions">${primary}
          ${m.status !== "missing" ? `<button class="btn icon" data-act="reveal" title="Show in file manager">${ICON.folder}</button>` : ""}
          <button class="btn ghost" data-act="locate" title="Use a folder you already have">Locate</button>
          ${m.status !== "missing" && !active ? `<button class="btn ghost danger" data-act="delete">Delete</button>` : ""}
          ${!m.builtin ? `<button class="btn ghost" data-act="forget">Remove</button>` : ""}
        </div>
        ${progress}${err}
      </div>`;
    });
    morph(this.list, rows.join("") || `<div class="empty">No models.</div>`);
  },
};
/* Best open models: public benchmark results per open-weight model. */
const BOARD_GROUPS = {
  all: { label: "Overview", keys: ["aa_intelligence", "arena_text", "gpqa_diamond", "swe_bench_verified", "terminal_bench", "aime"] },
  coding: { label: "Coding", keys: ["aa_coding", "swe_bench_verified", "aider_polyglot", "webdev_arena"] },
  agentic: { label: "Agents", keys: ["aa_agentic", "terminal_bench"] },
  reasoning: { label: "Reasoning", keys: ["aa_intelligence", "gpqa_diamond", "hle", "aime", "math_level_5", "livebench"] },
  chat: { label: "Chat", keys: ["arena_text"] },
};
modelsPage.board = {
  data: null,
  loading: false,
  error: "",
  group: "all",
  sort: "",
  fits: false,
  repo: false,
  q: "",
  limit: 50,
  async show(refresh = false) {
    const box = $("#tab-best");
    if (!box.firstChild) {
      box.innerHTML = `<div class="card stack">
          <div class="row"><h3>Best open models</h3><span class="spacer"></span><span class="small muted" id="board-at"></span><button class="btn ghost" data-act="board-refresh">Refresh</button></div>
          <div class="small muted">Open-weight models ranked by public benchmark results. Sources test different setups, so compare within a column, not across columns. A score is the best a model reached over its effort settings.</div>
          <form class="row wrap board-filters" id="board-filters">
            <div class="seg" id="board-groups">${Object.entries(BOARD_GROUPS).map(([k, g]) => `<button type="button" data-act="board-group" data-g="${k}" class="${k === this.group ? "on" : ""}">${g.label}</button>`).join("")}</div>
            <label class="check"><input type="checkbox" name="fits"> Fits this computer at 4-bit</label>
            <label class="check"><input type="checkbox" name="repo"> Weights on Hugging Face</label>
            <span class="spacer"></span>
            <input type="search" name="q" placeholder="Filter by name" autocomplete="off" spellcheck="false">
          </form>
          <div id="board-table"></div>
        </div>
        <div class="small faint" id="board-sources"></div>`;
      $("#board-filters").addEventListener("input", (e) => {
        const f = e.currentTarget;
        Object.assign(this, { fits: f.fits.checked, repo: f.repo.checked, q: f.q.value.trim().toLowerCase(), limit: 50 });
        this.render();
      });
      $("#board-filters").addEventListener("submit", (e) => e.preventDefault());
    }
    if (this.loading || (this.data && !refresh)) return this.render();
    this.loading = true;
    this.render();
    try { this.data = await invoke("board_get", { refresh }); this.error = ""; } catch (e) { this.error = errText(e); }
    this.loading = false;
    this.render();
  },
  rows() {
    const keys = BOARD_GROUPS[this.group].keys;
    const sort = keys.includes(this.sort) ? this.sort : keys[0];
    const rows = (this.data?.models || []).filter((m) =>
      keys.some((k) => m.scores[k] != null)
      && (!this.fits || m.fit === "fits" || m.fit === "budget")
      && (!this.repo || m.hf)
      && (!this.q || `${m.name} ${m.hf || ""} ${m.org}`.toLowerCase().includes(this.q)));
    // Sorted by the chosen column; rows without it follow, by how many of the
    // group's columns they have.
    rows.sort((a, b) => {
      const x = a.scores[sort], y = b.scores[sort];
      if (x != null || y != null) return x == null ? 1 : y == null ? -1 : y - x;
      return keys.filter((k) => b.scores[k] != null).length - keys.filter((k) => a.scores[k] != null).length;
    });
    return { keys, sort, rows };
  },
  render() {
    if (!$("#board-table")) return;
    const d = this.data;
    $("#board-at").textContent = this.loading ? "Updating..." : d ? `Updated ${dur(Math.max(60, Date.now() / 1000 - d.at))} ago` : "";
    if (!d) {
      morph($("#board-table"), this.error ? `<div class="small" style="color:var(--signal-err)">${esc(this.error)}</div>` : `<div class="small muted">Loading benchmark results...</div>`);
      return;
    }
    const metric = Object.fromEntries(d.metrics.map((m) => [m.key, m]));
    const { keys, sort, rows } = this.rows();
    const fmt = (m, v) => v == null ? `<span class="faint">-</span>` : m.unit === "%" ? v.toFixed(1) : Math.round(v);
    const FIT = { fits: ["ok", "Fits"], budget: ["warn", S.snap?.system.engine_supported ? "With a budget" : "From disk"], too_big: ["", "Too big"] };
    const size = (m) => m.params_b == null ? "" : `${m.params_b >= 1000 ? `${+(m.params_b / 1000).toFixed(1)}T` : `${+m.params_b.toFixed(1)}B`}${m.active_b ? ` · A${+m.active_b.toFixed(1)}B` : ""}`;
    const head = `<tr><th>#</th><th>Model</th><th>Size</th><th></th>${keys.map((k) => `<th class="num"><a data-act="board-sort" data-k="${k}" class="${k === sort ? "on" : ""}" title="${esc(`${metric[k].label}: ${metric[k].source}`)}">${esc(metric[k].label)}${k === sort ? " ↓" : ""}</a></th>`).join("")}<th></th></tr>`;
    const body = rows.slice(0, this.limit).map((m, i) => {
      const fit = FIT[m.fit];
      return `<tr data-key="${esc(m.key)}">
        <td class="faint mono">${i + 1}</td>
        <td><div class="board-name">${m.hf ? `<a data-act="board-open" data-k="${esc(m.key)}">${esc(m.name)}</a>` : esc(m.name)}${m.serves ? ` <span class="chip accent" title="A Qwen4 MoE model: tachyon serves its MLX 4-bit quants.">tachyon</span>` : ""}</div>
          <div class="small faint board-sub" title="${esc([m.hf || m.org, m.license && `License: ${m.license}`].filter(Boolean).join("\n"))}">${esc(m.hf || m.org || "")}</div></td>
        <td class="mono small">${size(m)}</td>
        <td>${fit ? `<span class="chip ${fit[0]}" title="Estimated from the parameter count at 4-bit.">${fit[1]}</span>` : ""}</td>
        ${keys.map((k) => `<td class="num mono${k === sort ? " on" : ""}">${fmt(metric[k], m.scores[k])}</td>`).join("")}
        <td><button class="btn ghost" data-act="board-find" data-k="${esc(m.key)}" title="Search Hugging Face for MLX weights of this model">MLX</button></td>
      </tr>`;
    }).join("");
    morph($("#board-table"), rows.length
      ? `<div class="board-scroll"><table class="board"><thead>${head}</thead><tbody>${body}</tbody></table></div>
         ${rows.length > this.limit ? `<div class="row"><button class="btn ghost" data-act="board-more">Show all ${rows.length}</button></div>` : ""}`
      : `<div class="small faint">No models match.</div>`);
    morph($("#board-sources"), `Sources: ${d.sources.map((s) => `<a data-act="board-src" data-url="${esc(s.url)}">${esc(s.name)}</a> (${esc(s.license)}, ${s.rows} results${s.error ? `, <span style="color:var(--signal-warn)" title="${esc(s.error)}">last update failed</span>` : ""})`).join("; ")}.`);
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
    case "board-open": return bm && run(() => invoke("open_url", { url: `https://huggingface.co/${bm.hf}` }));
    case "board-find": return bm && modelsPage.findMlx(bm.hf ? bm.hf.split("/")[1] : bm.name);
    case "board-src": return run(() => invoke("open_url", { url: b.dataset.url }));
    case "hub-probe": return modelsPage.probe(r);
    case "hub-open": return run(() => invoke("open_url", { url: `https://huggingface.co/${r.id}` }));
    case "hub-add": {
      const out = await run(() => invoke("model_add", { repo: r.id, kind: r.kind || "auto" }));
      if (out) {
        r.added = true;
        modelsPage.renderResults();
        toast(out.supported || out.kind !== "checkpoint" ? "info" : "warn", `Added ${out.repo}. Download it from the list above.${out.kind === "other" ? " It is not a model tachyon serves." : ""}`);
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
              <div class="help">${esc(s.help)}</div><div class="issue" hidden></div></div>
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
      const box = $(".issue", row);
      box.hidden = !issue;
      box.textContent = issue ? issue.message : "";
      box.classList.toggle("warn", issue && !issue.error);
      row.classList.toggle("field-error", !!issue?.error);
      row.classList.toggle("changed", (S.draft[key] ?? "") !== (S.saved[key] ?? ""));
      // One row also says what speed to expect: the memory budget on mlx,
      // the backend on cpu.
      box.classList.remove("info");
      if (pv.speed && key === pv.speed.key && !issue) {
        const sp = pv.speed;
        box.hidden = false;
        box.classList.add("info");
        box.textContent = sp.high > 0
          ? `Expect about ${sp.low.toFixed(0)}-${sp.high.toFixed(0)} tok/s decoding (${sp.note}; ${sp.source}).`
          : `${sp.note}.`;
      }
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
  try { found = await invoke("mesh_discover"); } catch (err) { box.innerHTML = `<div class="small" style="color:var(--signal-err)">${esc(errText(err))}</div>`; return; }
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
      this.el.innerHTML = `<div class="card row wrap">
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
      <div class="card agent" data-key="${a.id}" data-id="${a.id}">
        <div class="stack">
          <div class="row"><h3>${esc(a.name)}</h3><span class="chip">${esc(a.wire)}</span>
            ${a.binary ? (a.installed ? `<span class="chip ok">Installed</span>` : `<span class="chip">Not found on PATH</span>`) : ""}${conChip}</div>
          <div class="small muted">${esc(a.note)}${con?.connected ? ` Plain <code>${esc(a.binary)}</code> in any terminal uses tachyon too.` : ""}</div>
          ${con?.blocked ? `<div class="small faint">${esc(con.blocked)}</div>` : ""}
        </div>
        <div class="row">${conBtns}${a.launch ? `<button class="btn ${live ? "primary" : ""}" data-act="launch" ${a.installed ? "" : "disabled"}>${ICON.term} ${live ? "Open in terminal" : "Start server and open"}</button>` : ""}</div>
        <div class="snippets">${a.snippets.map((s, i) => `
          <details class="snippet" data-key="${a.id}-${i}"><summary>${esc(s.title)}</summary>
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
/* A voice conversation with OpenAI (`ui/realtime.js`), one at a time, from
   the chat or the Agent page. Its wave button lights while it runs and the
   bars move with the voices; the input's placeholder says what it does. */
/* The Model choice that opens Preferences, where cloud models are added
   with the user's own key. */
const CLOUD_PICK = "+cloud";
const CLOUD_OPTION = `<option value="${CLOUD_PICK}">Cloud models...</option>`;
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

const WAVE = `<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M3 8.5v3"/><path d="M6.5 6v8"/><path d="M10 3.5v13"/><path d="M13.5 6v8"/><path d="M17 8.5v3"/></svg>`;
// How far each bar may grow: the short outer ones most.
const BAR_MAX = [2.6, 1.6, 1.25, 1.6, 2.6];
const voice = {
  session: null,
  state: "",
  page: "",
  level: 0,
  holder: null,
  paint() {
    const on = !!this.state;
    document.querySelectorAll("[data-talk]").forEach((b) => {
      const mine = on && b.dataset.talk === this.page;
      b.hidden = !S.talkReady && !mine;
      b.disabled = on && !mine;
      b.classList.toggle("on", mine);
      b.setAttribute("aria-pressed", String(mine));
      b.title = mine ? `End the voice conversation (${this.state.toLowerCase()})` : "Talk by voice";
      if (!mine) b.querySelectorAll("path").forEach((p) => { p.style.transform = ""; });
    });
    const h = this.holder;
    if (h) h.el.placeholder = on ? `${this.state}...` : h.text;
    if (!on) this.holder = null;
  },
  // Every frame while it runs: each bar follows the loudness, with a slow
  // wave of its own so it stays alive while the model thinks.
  bars(level) {
    this.level = this.level * 0.6 + level * 0.4;
    const t = performance.now() / 260;
    document.querySelectorAll("[data-talk].on path").forEach((p, n) => {
      const i = n % BAR_MAX.length;
      const idle = 0.55 + 0.18 * Math.sin(t + i * 1.1);
      const live = this.level * (0.75 + 0.25 * Math.sin(t * 2.3 + i * 2));
      p.style.transform = `scaleY(${Math.min(BAR_MAX[i], idle + live * BAR_MAX[i]).toFixed(3)})`;
    });
  },
  set(state) {
    this.state = state;
    this.paint();
    chatPage.hint();
  },
  end() {
    this.session?.stop();
    this.session = null;
    this.set("");
    this.rest(false);
  },
  /* Tachy's own ears and voice rest while this one talks, and its agent
     answers ask_tachy only then (`tachy_talk`). */
  rest(on) { invoke("tachy_talk", { on }).catch(() => {}); },
  /* `o`: instructions, tools, call (a function the model calls) and on (its
     events, after the button's own). */
  async start(page, o) {
    this.page = page;
    const el = $(page === "agent" ? "#acp-text" : "#chat-text");
    this.holder = el ? { el, text: el.placeholder } : null;
    this.set("Connecting");
    this.rest(true);
    const session = await window.Realtime.start({
      invoke,
      instructions: o.instructions,
      tools: o.tools || [],
      call: o.call,
      on: (ev) => {
        if (ev.kind === "level") this.bars(Math.max(ev.you, ev.them));
        else if (ev.kind === "state") { if (this.state) this.set(ev.text); }
        else if (ev.kind === "error") toast("error", ev.message);
        else if (ev.kind === "closed") { this.session = null; this.set(""); this.rest(false); }
        o.on?.(ev);
      },
    });
    // Ended with a tap while it was still connecting: the call that came up goes too.
    if (session && this.state) this.session = session;
    else { session?.stop(); if (!this.state) this.rest(false); }
  },
};

const agentPage = {
  el: $("#page-agent"),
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
        <aside class="chat-list"><button class="btn" data-act="acp-new">New session</button><div id="acp-items" class="stack"></div></aside>
        <section class="chat-main">
          <div class="chat-head row" id="acp-head"></div>
          <div class="chat-log" id="acp-log"></div>
          <div class="chat-hint small faint" id="acp-hint"></div>
          <form class="chat-input" id="acp-form">
            <textarea id="acp-text" rows="1" placeholder="Ask the agent. Enter sends, Shift+Enter adds a line." spellcheck="false"></textarea>
            <button type="button" class="btn big talk-btn" data-talk="agent" id="acp-talk" aria-label="Talk by voice" hidden>${WAVE}</button>
            <button type="button" class="btn big mic" id="acp-mic" title="Dictate with Tachy's listening voice" aria-label="Dictate" aria-pressed="false"><svg viewBox="0 0 20 20"><rect x="7.5" y="2.5" width="5" height="9.5" rx="2.5"/><path d="M4.5 9.5a5.5 5.5 0 0 0 11 0M10 15v2.5"/></svg></button>
            <button class="btn primary big" id="acp-go">Send</button>
          </form>
        </section></div>`;
      const ta = $("#acp-text");
      ta.addEventListener("input", () => { ta.style.height = "auto"; ta.style.height = `${Math.min(200, ta.scrollHeight)}px`; });
      ta.addEventListener("keydown", (e) => {
        if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); $("#acp-form").requestSubmit(); }
      });
      $("#acp-talk").addEventListener("click", () => this.talk());
      // Dictation through Tachy's ears (`voice_dictate`): phrases land in the
      // input as they are heard, until the button is pressed again.
      const mic = $("#acp-mic");
      let dictation = null;
      let late = 0;
      const end = () => {
        dictation = null;
        clearTimeout(late);
        mic.classList.remove("on", "hearing");
        mic.setAttribute("aria-pressed", "false");
      };
      mic.addEventListener("click", async () => {
        if (dictation) {
          invoke("voice_dictate_stop").catch(() => {});
          late = setTimeout(end, 4000); // the last phrase normally ends it first
          return;
        }
        const ch = new window.__TAURI__.core.Channel();
        ch.onmessage = (m) => {
          if (dictation !== ch) return;
          if (m.text) {
            const v = ta.value;
            ta.value = v && !/\s$/.test(v) ? `${v} ${m.text}` : v + m.text;
            ta.dispatchEvent(new Event("input"));
          }
          if ("hearing" in m) mic.classList.toggle("hearing", !!m.hearing);
          if (m.error) { toast("error", m.error); end(); }
          if (m.done) end();
        };
        dictation = ch;
        mic.classList.add("on");
        mic.setAttribute("aria-pressed", "true");
        try { await invoke("voice_dictate", { onEvent: ch }); }
        catch (err) { end(); toast("error", errText(err)); }
      });
      $("#acp-form").addEventListener("submit", (e) => {
        e.preventDefault();
        const s = this.current();
        if (s?.st.busy && s.key) return invoke("acp_cancel", { key: s.key }).catch((err) => toast("error", errText(err)));
        const text = ta.value.trim();
        if (!text) return;
        ta.value = "";
        ta.style.height = "auto";
        this.send(text);
      });
      // A tool the user folded or opened stays so. A click, not the toggle
      // event: repaints toggle too.
      this.el.addEventListener("click", (e) => {
        const d = e.target.closest("summary")?.parentElement;
        const k = d?.dataset.key;
        const s = this.current();
        if (k?.startsWith("td-") && s?.st.tools[k.slice(3)]) s.st.tools[k.slice(3)].open = !d.open;
      }, true);
    }
    cloudModels(true);
    if (!this.kinds) {
      try { this.kinds = await invoke("acp_agents"); } catch (e) { this.kinds = { agents: [], missing: [errText(e)], cwd: "" }; }
    }
    this.choices = await invoke("builtin_choices").catch(() => null);
    await this.sync();
    this.renderAll();
    voice.paint();
    $("#acp-text").focus();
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
  hint() {
    const s = this.current();
    const go = $("#acp-go");
    if (!go) return;
    const busy = !!(s?.st.busy && s.key);
    const label = busy ? "Stop" : "Send";
    if (go.textContent !== label) { go.textContent = label; go.classList.toggle("primary", !busy); }
    const t = s?.st.ended ? "This session is over. Type to start a new one." : !s && !this.kinds?.agents.length ? "No agent to run: see below." : "";
    if ($("#acp-hint").textContent !== t) $("#acp-hint").textContent = t;
  },
  renderAll() {
    morph($("#acp-items"), this.list.map((s) => `<button class="chat-item ${s.id === this.active ? "active" : ""}" data-key="${s.id}" data-act="acp-open" data-id="${s.id}"><span class="dot ${s.st.ended ? "" : s.st.busy ? "warn" : "ok"}"></span>${esc(s.title)}</button>`).join("") || `<div class="small faint">No sessions yet.</div>`);
    this.renderHead();
    this.renderLog();
    this.hint();
  },
  renderHead() {
    const s = this.current();
    const head = $("#acp-head");
    if (!s) { head.innerHTML = `<span class="muted small">An agent works in a folder of yours, with the model this server runs or a cloud model.</span>`; return; }
    const cloud = (o) => isBuiltin(s.key) && o.id === "model";
    const selects = (s.st.options || []).filter((o) => o.type === "select" && ((o.options || []).length > 1 || cloud(o))).map((o) => `<label class="small muted row">${esc(o.name)} <select data-opt="${esc(o.id)}" ${s.key && !s.st.ended ? "" : "disabled"}>${o.options.map((v) => `<option value="${esc(v.value)}" ${v.value === o.currentValue ? "selected" : ""}>${esc(v.name)}</option>`).join("")}${cloud(o) ? CLOUD_OPTION : ""}</select></label>`).join("");
    morph(head, `<b class="chat-title" title="${esc(s.cwd)}">${esc(s.name)} <span class="faint mono small">${esc(s.cwd.replace(/^\/Users\/[^/]+/, "~"))}</span></b>${selects}<span class="small faint" data-key="usage">${esc(AC.usageText(s.st.usage))}</span><button class="btn ghost" data-act="acp-close">${s.st.ended ? "Remove" : "End"}</button>`);
  },
  renderLog() {
    const log = $("#acp-log");
    const s = this.current();
    const atBottom = log.scrollTop + log.clientHeight >= log.scrollHeight - 60;
    if (!s) {
      const k = this.kinds || { agents: [], missing: [] };
      const pick = S.acpAgent || k.agents[0]?.id || "";
      morph(log, `<div class="agent-start" data-key="start">
        <h3>Start an agent</h3>
        <div class="small muted">A coding agent (omp, Claude Code) reads and edits files in the folder you pick and runs commands there, with the model this server runs; it asks before a shell command. The Tachyon agent needs nothing installed: it answers with the server's model or a cloud model you picked, works on files there, fetches pages and runs JavaScript, and asks before it changes a file. File edits show up below as diffs.</div>
        <div class="row wrap">
          <label class="small muted row">Agent <select id="acp-agent" ${k.agents.length ? "" : "disabled"}>${k.agents.map((a) => `<option value="${esc(a.id)}" ${a.id === pick ? "selected" : ""}>${esc(a.name)}</option>`).join("") || `<option>None found</option>`}</select></label>
          <label class="small muted row" style="flex:1">Folder <input type="text" id="acp-cwd" style="flex:1" placeholder="home folder" spellcheck="false" value="${esc(S.acpCwd ?? k.cwd ?? "")}"></label>
        </div>
        ${pick === BUILTIN ? `<div class="row wrap">${(this.choices || []).map((o) => `<label class="small muted row">${esc(o.name)} <select data-pre="${esc(o.id)}">${o.options.map((v) => `<option value="${esc(v.value)}" ${v.value === o.currentValue ? "selected" : ""}>${esc(v.name)}</option>`).join("")}${o.id === "model" ? CLOUD_OPTION : ""}</select></label>`).join("")}</div>` : ""}
        ${(k.missing || []).map((m) => `<div class="small faint">${esc(m)}</div>`).join("")}
        <div class="small faint">Type below to start.</div>
      </div>`);
      return;
    }
    morph(log, AC.planHtml(s.st.plan) + AC.html(s.st, s.cwd));
    if (atBottom) log.scrollTop = log.scrollHeight;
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
  talk() {
    if (voice.state) return voice.end();
    const s = this.current();
    const soFar = (s ? s.st.items : [])
      .filter((i) => i.type === "user" || i.type === "text")
      .map((i) => ({ role: i.type === "user" ? "user" : "assistant", content: i.text }));
    return voice.start("agent", {
      instructions: window.Realtime.context(soFar, 6000, SCREEN ? `${window.Realtime.AGENT_VOICE} ${TACHY_LINE}` : window.Realtime.AGENT_VOICE),
      tools: [
        { ...window.Realtime.ASK_AGENT, description: "Hands a request to the agent of this session, which works on the files in its folder, fetches pages and runs JavaScript (a coding agent also runs commands there); it answers in text. Use it for anything about the files or the work in hand." },
        ...(SCREEN ? [ASK_TACHY] : []),
      ],
      call: (name, args) => (name === "ask_agent" ? this.ask(String(args.request || "")) : name === "ask_tachy" ? askTachy(args) : "There is no such function."),
    });
  },
  // A request the voice hands to the agent: sent as if typed, and answered
  // with the agent's words once its turn ends.
  async ask(text) {
    text = text.trim();
    if (!text) return "The request was empty.";
    if (this.current()?.st.busy) return "The agent is still busy with the last request.";
    const s = await this.send(text);
    if (!s?.key) return "The agent did not start.";
    while (s.st.busy && voice.state) await new Promise((r) => setTimeout(r, 300));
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
    return invoke("acp_answer", { key: s.key, id, option: b.dataset.opt }).catch((err) => toast("error", errText(err)));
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
agentPage.el.addEventListener("change", async (e) => {
  if (e.target.value === CLOUD_PICK) { agentPage.renderAll(); go("prefs"); return; }
  if (e.target.id === "acp-agent") { S.acpAgent = e.target.value; agentPage.renderAll(); return; }
  const pre = e.target.dataset?.pre;
  if (pre) {
    try { agentPage.choices = await invoke("builtin_choose", { option: pre, value: e.target.value }); } catch (err) { toast("error", errText(err)); }
    agentPage.renderAll();
    return;
  }
  const s = agentPage.current();
  const opt = e.target.dataset?.opt;
  if (!s || !opt || !s.key) return;
  try {
    const opts = await invoke("acp_option", { key: s.key, option: opt, value: e.target.value });
    if (Array.isArray(opts)) s.st.options = opts;
  } catch (err) { toast("error", errText(err)); }
  agentPage.renderAll();
});

/* ---------- chat page ---------- */
const { render: mdRender, splitThink, chatStream } = window.chatCore;
const chatPage = {
  el: $("#page-chat"),
  ready: false,
  saveTimer: 0,
  frame: 0,
  async show() {
    cloudModels(true).then(() => { if (S.page === "chat") this.renderAll(); });
    if (!this.ready) {
      this.ready = true;
      this.el.innerHTML = `<div class="chat">
        <aside class="chat-list"><button class="btn" data-act="chat-new">New chat</button><div id="chat-items" class="stack"></div></aside>
        <section class="chat-main">
          <div class="chat-head row" id="chat-head"></div>
          <div class="chat-log" id="chat-log"></div>
          <div class="chat-hint small faint" id="chat-hint"></div>
          <form class="chat-input" id="chat-form">
            <textarea id="chat-text" rows="1" placeholder="Message the local model. Enter sends, Shift+Enter adds a line." spellcheck="false"></textarea>
            <button type="button" class="btn big talk-btn" data-talk="chat" data-act="chat-talk" aria-label="Talk by voice" hidden>${WAVE}</button>
            <button class="btn primary big" id="chat-go">Send</button>
          </form>
        </section></div>`;
      const ta = $("#chat-text");
      ta.addEventListener("input", () => { ta.style.height = "auto"; ta.style.height = `${Math.min(200, ta.scrollHeight)}px`; });
      ta.addEventListener("keydown", (e) => {
        if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); $("#chat-form").requestSubmit(); }
      });
      $("#chat-form").addEventListener("submit", (e) => {
        e.preventDefault();
        if (S.chatBusy) return invoke("chat_stop", { id: S.chatBusy.id });
        const text = ta.value.trim();
        if (!text) return;
        ta.value = "";
        ta.style.height = "auto";
        this.send(this.current(true), text);
      });
      try {
        const saved = await invoke("chats_load");
        if (Array.isArray(saved) && !S.chats.length) S.chats = saved;
      } catch {}
    }
    this.renderAll();
    voice.paint();
    $("#chat-text").focus();
  },
  tick() { this.hint(); },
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
    const el = $("#chat-hint");
    if (!el) return;
    const s = S.snap;
    const phase = s?.server.phase;
    let t = "";
    const cloud = this.current(false)?.model;
    if (cloud) t = `The messages of this chat go to ${cloudName(cloud)}.`;
    else if (s && !["ready", "external"].includes(phase)) t = s.remote ? "The remote server does not answer." : phase === "starting" ? "The model is loading." : "The server starts when you send a message.";
    if (el.textContent !== t) el.textContent = t;
    const go = $("#chat-go");
    const label = S.chatBusy ? "Stop" : "Send";
    if (go.textContent !== label) { go.textContent = label; go.classList.toggle("primary", !S.chatBusy); }
    if (voice.page === "chat" && voice.session) el.textContent = "Voice conversation with OpenAI: your voice goes there, and the chat so far.";
  },
  // A voice conversation in this chat: both sides' words land in the chat as
  // they are said.
  talk() {
    if (voice.state) return voice.end();
    const c = this.current(true);
    const heard = new Map();
    const said = new Map();
    let at = -1;
    this.renderAll();
    return voice.start("chat", {
      instructions: window.Realtime.context(c.messages, 6000, SCREEN ? `You are talking with the user by voice. Answer briefly and naturally, in the language the user speaks. ${TACHY_LINE}` : undefined),
      tools: SCREEN ? [ASK_TACHY] : [],
      call: (name, args) => (name === "ask_tachy" ? askTachy(args) : "There is no such function."),
      on: (ev) => {
        if (ev.kind === "level") return;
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
          if (S.page === "chat") this.renderLog();
          if (ev.done) this.save();
        } else if (ev.kind === "closed") { if (S.page === "chat") this.renderAll(); this.save(); }
        this.hint();
      },
    });
  },
  renderAll() {
    morph($("#chat-items"), S.chats.map((c) => `<button class="chat-item ${c.id === S.chatActive ? "active" : ""}" data-key="${c.id}" data-act="chat-open" data-id="${c.id}">${esc(c.title)}</button>`).join("") || `<div class="small faint">No chats yet.</div>`);
    const c = this.current(false);
    // Before the first message the choice is the next chat's model.
    const model = c ? c.model : S.chatModel;
    const models = [["", S.snap?.remote ? "Remote server" : "Tachyon server"], ...(S.cloudModels || []).map((m) => [m.id, m.name])];
    if (model && !models.some(([v]) => v === model)) models.push([model, `${model} (no longer picked)`]);
    const pick = `<label class="small muted row">Model <select data-opt="model">${models.map(([v, l]) => `<option value="${esc(v)}" ${(model || "") === v ? "selected" : ""}>${esc(l)}</option>`).join("")}${CLOUD_OPTION}</select></label>`;
    $("#chat-head").innerHTML = c ? `<b class="chat-title">${esc(c.title)}</b>
      ${pick}
      ${this.reasoning(c)}
      <label class="small muted row">Temp <input type="number" step="0.1" min="0" max="2" data-opt="temperature" value="${esc(c.temperature)}" placeholder="auto"></label>
      <label class="small muted row">Max <input type="number" step="64" min="0" data-opt="maxTokens" value="${esc(c.maxTokens)}" placeholder="none"></label>
      <button class="btn ghost danger" data-act="chat-delete">Delete</button>` : `${pick}<span class="muted small">Chats stay in memory${S.prefs?.chat_save ? " and on disk" : ""}. Turn on saving in Preferences to keep them.</span>`;
    this.renderLog();
    this.hint();
  },
  /* The levels a cloud model takes as its provider lists them (`src/cloud.rs`
     LEVELS); a server's and an unlisted model's, the usual ones. */
  reasoning(c) {
    const NAMES = { off: "Off", on: "On", minimal: "Minimal", low: "Low", medium: "Medium", high: "High", xhigh: "Extra high", max: "Max" };
    const levels = (S.cloudModels || []).find((m) => m.id === c.model)?.levels;
    const opts = levels
      ? [["", "Provider default"], ...levels.map((l) => [l === "off" ? "none" : l, NAMES[l] || l])]
      : [["", "Server default"], ["none", "Off"], ["low", "Low"], ["medium", "Medium"], ["high", "High"]];
    if (opts.length < 2) return "";
    return `<label class="small muted row">Reasoning <select data-opt="reasoning">${opts.map(([v, l]) => `<option value="${v}" ${c.reasoning === v ? "selected" : ""}>${l}</option>`).join("")}</select></label>`;
  },
  renderLog() {
    const c = this.current(false);
    const log = $("#chat-log");
    const atBottom = log.scrollTop + log.clientHeight >= log.scrollHeight - 40;
    if (!c || !c.messages.length) {
      morph(log, `<div class="chat-empty"><svg class="mark big" viewBox="0 0 48 48" aria-hidden="true">${$(".brand .mark").innerHTML}</svg><div class="muted">${(c ? c.model : S.chatModel) ? `Ask ${esc(cloudName(c ? c.model : S.chatModel))}. The chat's messages go to that provider.` : `Ask the model running in tachyon. Nothing leaves this computer${S.snap?.remote ? " except to your remote server" : ""}.`}</div></div>`);
      return;
    }
    morph(log, c.messages.map((m, i) => this.message(m, i, i === c.messages.length - 1)).join(""));
    if (atBottom) log.scrollTop = log.scrollHeight;
  },
  message(m, i, last) {
    if (m.role === "user") return `<div class="msg user" data-key="m${i}"><div class="bubble selectable">${esc(m.content)}</div></div>`;
    const parts = splitThink(m.content);
    const think = (m.reasoning || "") + parts.think;
    const thinking = m.pending && !parts.answer && (think || parts.open);
    const foot = m.stats ? `${m.stats.tokens ?? "-"} tokens${m.stats.tps ? `, ${m.stats.tps.toFixed(1)} tok/s` : ""}${m.stats.ttft_ms != null ? `, first token ${m.stats.ttft_ms} ms` : ""}` : "";
    return `<div class="msg assistant" data-key="m${i}">
      ${think ? `<details class="think" data-key="t${i}" ${thinking ? "open" : ""}><summary>${thinking ? "Thinking..." : "Reasoning"}</summary><div class="md selectable">${mdRender(think)}</div></details>` : ""}
      <div class="md selectable">${mdRender(parts.answer)}${m.pending && !parts.answer && !think ? `<span class="muted">${esc(m.status || "...")}</span>` : ""}</div>
      ${m.error ? `<div class="msg-err selectable">${esc(m.error)}</div>` : ""}
      ${m.pending ? "" : `<div class="msg-foot"><span>${foot}</span><button class="btn ghost" data-act="msg-copy" data-i="${i}">${ICON.copy} Copy</button>${last ? `<button class="btn ghost" data-act="msg-again">Regenerate</button>` : ""}</div>`}
    </div>`;
  },
  schedule() {
    if (this.frame) return;
    this.frame = requestAnimationFrame(() => { this.frame = 0; if (S.page === "chat") this.renderLog(); });
  },
  save() {
    clearTimeout(this.saveTimer);
    this.saveTimer = setTimeout(() => invoke("chats_store", { chats: S.chats.map((c) => ({ ...c, messages: c.messages.filter((m) => !m.pending) })) }).catch(() => {}), 800);
  },
  async send(c, text) {
    if (text) {
      c.messages.push({ role: "user", content: text });
      if (c.title === "New chat") c.title = text.replace(/\s+/g, " ").slice(0, 48);
    }
    const msg = { role: "assistant", content: "", reasoning: "", pending: true, status: "" };
    c.messages.push(msg);
    const id = Date.now();
    S.chatBusy = { id, chat: c.id };
    this.renderAll();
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
      }, (ev) => {
        if (ev.kind === "status") msg.status = ev.text;
        else if (ev.kind === "delta") { msg.content += ev.content; msg.reasoning += ev.reasoning; }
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
  const b = e.target.closest("[data-act]");
  if (!b) return;
  const c = chatPage.current(false);
  switch (b.dataset.act) {
    case "chat-talk": return chatPage.talk();
    case "chat-new": S.chatActive = null; chatPage.current(true); chatPage.renderAll(); $("#chat-text").focus(); break;
    case "chat-open": S.chatActive = Number(b.dataset.id); chatPage.renderAll(); break;
    case "chat-delete":
      if (S.chatBusy?.chat === c.id) await invoke("chat_stop", { id: S.chatBusy.id });
      S.chats = S.chats.filter((x) => x !== c);
      S.chatActive = S.chats[0]?.id ?? null;
      chatPage.renderAll();
      chatPage.save();
      break;
    case "copy-code": copy(b.closest(".md-code").querySelector("pre").textContent); break;
    case "msg-copy": copy(splitThink(c.messages[Number(b.dataset.i)].content).answer); break;
    case "msg-again":
      if (S.chatBusy) return;
      if (c.messages[c.messages.length - 1]?.role === "assistant") c.messages.pop();
      chatPage.send(c, null);
      break;
  }
});
chatPage.el.addEventListener("change", (e) => {
  const k = e.target.dataset.opt;
  if (!k) return;
  if (e.target.value === CLOUD_PICK) { chatPage.renderAll(); go("prefs"); return; }
  const c = chatPage.current(false);
  if (!c) {
    if (k === "model") { S.chatModel = e.target.value; chatPage.renderAll(); }
    return;
  }
  c[k] = e.target.value;
  // A new chat starts with the model picked last.
  if (k === "model") { S.chatModel = c.model; chatPage.hint(); }
  chatPage.save();
});

// The cloud models picked in Preferences (`src/cloud.rs`), for the chat's model list.
async function cloudModels(fresh) {
  if (S.cloudModels && !fresh) return S.cloudModels;
  try {
    const v = await invoke("cloud_state");
    S.talkReady = !!v.talk?.ready;
    voice.paint();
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
        <pre class="log selectable mono" id="log"></pre>`;
      this.pre = $("#log", this.el);
      this.el.addEventListener("click", async (e) => {
        const b = e.target.closest("[data-act]");
        if (!b) return;
        if (b.dataset.act === "copy") copy(S.logLines.map((l) => l.text).join("\n"));
        if (b.dataset.act === "diagnostics") {
          try { await copy(await invoke("diagnostics")); } catch (e) { toast("error", errText(e), 9000); }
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
    <div class="card stack" id="engine-card"></div>
    <div class="card stack" id="update-card"></div>`;
    window.CloudUI.mount($("#cloud-card"), {
      invoke,
      say: (text, bad) => toast(bad ? "error" : "info", text),
      open: (url) => run(() => invoke("open_url", { url })),
      changed: () => cloudModels(true),
    });
    this.voices();
    this.share();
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
      } catch (err) { this.playing = ""; toast("error", errText(err)); }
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
    try { await invoke("voice_download", { id, onEvent: ch }); toast("info", "Downloaded."); }
    catch (err) { toast("error", errText(err)); }
    this.voiceDl = null;
    this.voices();
  },
  async engine() {
    let e;
    try { e = await invoke("engine_get"); } catch { return; }
    const pr = e.progress;
    const busy = ["downloading", "checking", "unpacking"].includes(pr.phase);
    const mb = (n) => `${Math.round(n / 1048576)} MB`;
    const state = busy
      ? `${pr.phase === "downloading" ? `Downloading ${mb(pr.done)}${pr.total ? ` of ${mb(pr.total)}` : ""}` : pr.phase === "checking" ? "Checking the signature" : "Unpacking"}...`
      : e.cli ? `<span class="mono selectable">${esc(e.cli)}</span>` : "No tachyon-cli found on this computer.";
    const own = e.managed_version;
    const action = !e.available || busy ? ""
      : !e.cli ? `Install engine ${esc(e.version)}`
      : own && own !== e.version ? `Update engine to ${esc(e.version)}` : "";
    morph($("#engine-card"), `<div class="row"><h3>Engine</h3><span class="spacer"></span>
        ${action ? `<button class="btn primary" data-act="engine-install">${action}</button>` : ""}</div>
      <div class="small muted">${state}</div>
      ${pr.phase === "failed" && pr.error ? `<div class="small" style="color:var(--signal-err)">${esc(pr.error)}</div>` : ""}
      ${!e.cli && !e.available ? `<div class="small muted">Install tachyon-cli from the release page or with the install script, or set its path above.</div>` : ""}`);
    clearTimeout(this.engineTimer);
    if (busy) this.engineTimer = setTimeout(() => this.engine(), 1000);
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
            <div class="row small"><label class="switch"><input type="checkbox" id="share-agents" ${sh.agents ? "checked" : ""}><span></span></label><span>Coding agents: the share token can also run omp or Claude Code here, in your folders, from the phone app or page. Other client tokens cannot. The share is plain HTTP: use it on a network you trust, or over Tailscale.</span></div>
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
      try { found = await invoke("share_discover"); } catch (err) { box.innerHTML = `<div class="small" style="color:var(--signal-err)">${esc(errText(err))}</div>`; return; }
      prefsPage.found = found.filter((f) => !f.own);
      box.innerHTML = prefsPage.found.map((f, i) => `<div class="row small"><b>${esc(f.name)}</b><span class="mono">${esc(f.url)}</span><span class="faint">${esc(f.model)}</span><span class="spacer"></span><button type="button" class="btn" data-act="use-found" data-i="${i}">Use</button></div>`).join("")
        || `<div class="small muted">No shared tachyon servers found. On the other computer, turn on Share on the network in Tachyon's preferences.</div>`;
      return;
    }
    case "use-found": {
      const f = prefsPage.found[Number(b.dataset.i)];
      $("#prefs-form").remote_url.value = f.url;
      $("#prefs-form").remote_token.focus();
      return toast("info", "Paste the other computer's token, then Save.");
    }
    case "share-copy-url": return copy(sh.url || "");
    case "share-copy-token": return copy(sh.token);
    case "share-copy-phone": return copy(sh.phone_url || "");
    case "share-new":
      if (!(await ask({ title: "Make a new token?", body: "Clients that use the current token stop working until they get the new one.", ok: "New token" }))) return;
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
go("server");
tick();
