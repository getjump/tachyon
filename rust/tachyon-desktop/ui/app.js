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
  const act = { "start-force": "Start anyway", restart: "Restart now" };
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
    if (ok) toast("info", typeof ok === "function" ? ok(r) : ok);
    return r;
  } catch (e) {
    toast("error", errText(e), 9000);
    return undefined;
  } finally {
    tick();
  }
}

/* ---------- chrome ---------- */
const TITLES = { server: "Server", models: "Models", settings: "Settings", agents: "Agents", logs: "Log", prefs: "Preferences" };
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
  chip.className = `status-chip s-${v.phase}`;
  $(".text", chip).textContent = PHASE[v.phase] || v.phase;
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
  else if (!s.system.engine_supported) msg = "The tachyon engine runs on Apple Silicon Macs. On this computer, download models, run the Mock profile to wire up clients, or connect to a Mac in Preferences.";
  else if (!s.cli_found) msg = `tachyon-cli was not found${s.cli ? ` at ${esc(s.cli)}` : ""}. Build it with <code>cargo build --release -p tachyon-cli</code> or set its path in Preferences.`;
  banner.hidden = !msg;
  if (msg && banner.dataset.msg !== msg) { banner.innerHTML = msg; banner.dataset.msg = msg; }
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
    const url = v.base_url ? `${v.base_url}/v1` : "";
    let title, sub;
    switch (v.phase) {
      case "ready":
        title = esc(v.model_id);
        sub = `Serving at <span class="mono selectable">${esc(url)}</span>${v.uptime_s != null ? ` - up ${dur(v.uptime_s)}` : ""}${v.load_s ? `, loaded in ${v.load_s.toFixed(1)} s` : ""}`;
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
        title = "The server is stopped";
        sub = S.profileView
          ? `Profile <b>${esc(s.profile)}</b> serves <span class="mono selectable">${esc(S.profileView.checkpoint)}</span>`
          : "";
    }
    const canStart = !s.remote && v.phase !== "external";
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
          <div class="row"><h3>Memory</h3><span class="spacer"></span><span class="small muted mono">${gb(sys.mem_total - sys.mem_available)} of ${gb(sys.mem_total)} used</span></div>
          <div class="meter"><span class="model" style="width:${rssPct.toFixed(1)}%"></span><span class="used" style="width:${Math.max(0, usedPct - rssPct).toFixed(1)}%"></span></div>
          <div class="small muted">${sys.swap_used > 1e9 ? `Swap in use: <span class="mono">${gb(sys.swap_used)}</span>. Heavy swapping slows decoding; a memory budget avoids it.` : "No heavy swapping."}${s.lock_present ? " The model lock is held by another process." : ""}</div>
        </div>
        <div class="card stack">
          <div class="row"><h3>Test prompt</h3><span class="spacer"></span>
            <button class="btn" data-act="smoke" ${live ? "" : "disabled"}>Send</button></div>
          <div class="small ${smoke?.error ? "" : "muted"} selectable" style="${smoke?.error ? "color:var(--signal-err)" : ""}">
            ${smoke ? (smoke.pending ? "Waiting for the reply..." : smoke.error ? esc(smoke.error) : `"${esc(smoke.text)}" <span class="mono">${smoke.ms} ms${smoke.tokens ? `, ${smoke.tokens} tokens` : ""}</span>`) : "Sends one short chat request and shows the reply and latency."}
          </div>
        </div>
      </div>
      ${S.profileView && !s.remote ? `<div class="card stack">
        <div class="row"><h3>Command</h3><span class="spacer"></span>
          <button class="btn ghost" data-act="copy-cmd">${ICON.copy} Copy</button>
          <button class="btn ghost" data-act="settings">Edit settings</button></div>
        <pre class="cmd selectable">${esc(S.profileView.command)}</pre></div>` : ""}
    `);
  },
};
serverPage.el.addEventListener("click", async (e) => {
  const b = e.target.closest("[data-act]");
  if (!b || b.disabled) return;
  const v = S.snap?.server;
  switch (b.dataset.act) {
    case "start": return startServer(false);
    case "stop": return run(() => invoke("server_stop"));
    case "restart": return run(() => invoke("server_restart"));
    case "copy-url": return copy(`${v.base_url}/v1`);
    case "copy-cmd": return copy(S.profileView.command);
    case "logs": return go("logs");
    case "settings": return go("settings");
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
  show() {
    if (!this.list) {
      this.el.innerHTML = `<div id="model-list" class="stack"></div>
        <div class="card stack">
          <h3>Add a model from Hugging Face</h3>
          <div class="small muted">tachyon serves Qwen4 MoE checkpoints in MLX 4-bit format and DFlash drafts. Other repos download, but the server will not load them.</div>
          <form class="add-model" id="add-model">
            <input type="text" name="repo" placeholder="org/model-name" autocomplete="off" spellcheck="false">
            <select name="kind"><option value="auto">Detect</option><option value="checkpoint">Checkpoint</option><option value="dflash">DFlash draft</option><option value="other">Other</option></select>
            <button class="btn">Add</button>
          </form>
        </div>`;
      this.list = $("#model-list", this.el);
      $("#add-model").addEventListener("submit", async (e) => {
        e.preventDefault();
        const f = e.target;
        const r = await run(() => invoke("model_add", { repo: f.repo.value, kind: f.kind.value }));
        if (r) {
          f.repo.value = "";
          toast(r.supported || r.kind !== "checkpoint" ? "info" : "warn", `Added ${r.repo}${r.architectures.length ? ` (${r.architectures.join(", ")})` : ""}.${r.kind === "other" ? " It is not a model tachyon serves." : ""}`);
          this.refresh();
        }
      });
    }
    this.refresh();
  },
  tick() {
    if (Date.now() - this.timer > 1500) this.refresh();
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
      else if (m.kind !== "other" && (!m.in_use || m.kind === "dflash")) primary = `<button class="btn ${m.in_use ? "" : "primary"}" data-act="use">${useLabel}</button>`;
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
            ${m.supported ? "" : `<span class="chip warn">Unsupported architecture</span>`}</div>
          ${m.description ? `<div class="muted">${esc(m.description)}</div>` : ""}
          <div class="facts">
            <a data-act="hf">${esc(m.repo)}</a>
            ${size ? `<span class="mono">${gb(size)}</span>` : ""}
            ${m.on_disk && m.status !== "missing" ? `<span>on disk <span class="mono">${gb(m.on_disk)}</span></span>` : ""}
            <span class="mono faint selectable">${esc(m.path)}</span>
          </div>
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
modelsPage.el.addEventListener("click", async (e) => {
  const b = e.target.closest("[data-act]");
  if (!b || b.disabled) return;
  const id = b.closest("[data-id]")?.dataset.id;
  const m = S.models?.find((x) => x.id === id);
  if (!m) return;
  switch (b.dataset.act) {
    case "download": await run(() => invoke("model_download", { id })); break;
    case "cancel": await run(() => invoke("model_cancel", { id }), "Download paused. Resume continues where it stopped."); break;
    case "dismiss": await run(() => invoke("model_dismiss", { id })); break;
    case "use": await run(() => invoke("model_use", { id })); break;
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
      case "json":
        return `<textarea id="${id}" data-key="${s.key}" rows="2" spellcheck="false" placeholder="not set">${esc(v)}</textarea>`;
      default: {
        const type = s.type === "secret" ? "password" : "text";
        const ph = s.default ? `${s.default} (default)` : s.type === "path" ? "not set" : "not set";
        return `<input type="${type}" id="${id}" data-key="${s.key}" value="${esc(v)}" placeholder="${esc(ph)}" spellcheck="false" autocomplete="off">`;
      }
    }
  },
  render() {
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
      ${groups.map((g) => {
        const items = g.items.filter((s) => this.advanced || !s.advanced || (S.draft[s.key] ?? "") !== "");
        if (!items.length) return "";
        return `<div class="card group"><div class="group-head"><h3>${esc(g.name)}</h3></div>
          ${items.map((s) => `<div class="setting" data-row="${s.key}">
            <div><span class="name">${esc(s.label)}</span><span class="key">${esc(s.key)}</span>
              <div class="help">${esc(s.help)}</div><div class="issue" hidden></div></div>
            <div class="control">${this.control(s)}</div></div>`).join("")}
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
    }
  },
};
settingsPage.el.addEventListener("input", (e) => { if (e.target.dataset.key) settingsPage.read(e.target); });
settingsPage.el.addEventListener("change", (e) => { if (e.target.dataset.key) settingsPage.read(e.target); });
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
        <div id="agent-list" class="stack"></div>`;
      this.list = $("#agent-list", this.el);
      S.prefs = await invoke("prefs_get");
      $("#agent-cwd").value = S.prefs.agent_cwd || "";
    }
    this.refresh();
  },
  tick() {
    if (Date.now() - this.timer > 5000) this.refresh();
  },
  async refresh() {
    this.timer = Date.now();
    try { S.agents = await invoke("agents_list"); } catch { return; }
    const live = ["ready", "external"].includes(S.snap?.server.phase);
    morph(this.list, S.agents.map((a) => `
      <div class="card agent" data-key="${a.id}" data-id="${a.id}">
        <div class="stack">
          <div class="row"><h3>${esc(a.name)}</h3><span class="chip">${esc(a.wire)}</span>
            ${a.binary ? (a.installed ? `<span class="chip ok">Installed</span>` : `<span class="chip">Not found on PATH</span>`) : ""}</div>
          <div class="small muted">${esc(a.note)}</div>
        </div>
        <div class="row">${a.launch ? `<button class="btn ${live ? "primary" : ""}" data-act="launch" ${a.installed ? "" : "disabled"}>${ICON.term} ${live ? "Open in terminal" : "Start server and open"}</button>` : ""}</div>
        <div class="snippets">${a.snippets.map((s, i) => `
          <details class="snippet" data-key="${a.id}-${i}"><summary>${esc(s.title)}</summary>
            <div class="code"><pre class="selectable">${esc(s.text)}</pre><button class="btn" data-act="copy" data-i="${i}">${ICON.copy} Copy</button></div>
          </details>`).join("")}</div>
      </div>`).join(""));
  },
};
agentsPage.el.addEventListener("click", async (e) => {
  const b = e.target.closest("[data-act]");
  if (!b || b.disabled) return;
  const id = b.closest("[data-id]")?.dataset.id;
  const a = S.agents?.find((x) => x.id === id);
  if (!a) return;
  if (b.dataset.act === "copy") return copy(a.snippets[Number(b.dataset.i)].text);
  if (b.dataset.act === "launch") {
    const cwd = $("#agent-cwd").value.trim();
    await run(() => invoke("agent_launch", { id, cwd: cwd || null }), (msg) => msg);
  }
});
$("#page-agents").addEventListener("change", async (e) => {
  if (e.target.id !== "agent-cwd") return;
  const p = await invoke("prefs_get");
  await run(() => invoke("prefs_set", { prefs: { binary: p.binary, models_dir: p.models_dir, hf_endpoint: p.hf_endpoint, hf_token: null, remote_url: p.remote_url, agent_cwd: e.target.value, stop_on_quit: p.stop_on_quit } }));
});

/* ---------- logs page ---------- */
const logsPage = {
  el: $("#page-logs"),
  pre: null,
  show() {
    if (!this.pre) {
      this.el.innerHTML = `<div class="row"><span class="muted small">Output of the server this app started. The last 4000 lines are kept.</span><span class="spacer"></span>
        <button class="btn ghost" data-act="copy">${ICON.copy} Copy</button><button class="btn ghost" data-act="clear">Clear</button></div>
        <pre class="log selectable mono" id="log"></pre>`;
      this.pre = $("#log", this.el);
      this.el.addEventListener("click", (e) => {
        const b = e.target.closest("[data-act]");
        if (b?.dataset.act === "copy") copy(S.logLines.map((l) => l.text).join("\n"));
        if (b?.dataset.act === "clear") { S.logLines = []; this.pre.textContent = ""; }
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
    this.el.innerHTML = `<form class="card" id="prefs-form">
      ${row("tachyon-cli", "The server binary. Empty: found next to this app, in a target/release build or on PATH.", `<input type="text" name="binary" style="width:100%" value="${esc(p.binary)}" placeholder="${esc(p.binary_resolved || "not found")}" spellcheck="false">`)}
      ${row("Models folder", "Where downloads go; each model gets its own folder.", `<input type="text" name="models_dir" style="width:100%" value="${esc(p.models_dir)}" placeholder="${esc(p.models_dir_resolved)}" spellcheck="false">`)}
      ${row("Hugging Face token", p.hf_token_source === "environment" ? "Found in HF_TOKEN or the Hugging Face CLI login." : "Needed for gated or private repos. Stored in this app's config file, readable only by you.", `<input type="password" name="hf_token" style="width:100%" placeholder="${p.hf_token_set ? "set" : "not set"}" autocomplete="off">`)}
      ${row("Hugging Face endpoint", "A mirror, if you use one.", `<input type="text" name="hf_endpoint" style="width:100%" value="${esc(p.hf_endpoint)}" placeholder="https://huggingface.co" spellcheck="false">`)}
      ${row("Remote server", "Use a tachyon server on another machine, for example a Mac on your network. Empty: run it on this computer.", `<input type="text" name="remote_url" style="width:100%" value="${esc(p.remote_url)}" placeholder="this computer" spellcheck="false">`)}
      ${row("Stop the server on quit", "Quitting the app stops a server it started.", `<label class="switch"><input type="checkbox" name="stop_on_quit" ${p.stop_on_quit ? "checked" : ""}><span></span></label>`)}
      <div class="row" style="margin-top:16px"><span class="small faint mono selectable">${esc(p.config_path)}</span><span class="spacer"></span>
        <button type="button" class="btn ghost danger" data-act="quit">Quit Tachyon</button>
        <button class="btn primary">Save</button></div>
    </form>`;
    $("#prefs-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const f = e.target;
      const token = f.hf_token.value;
      await run(() => invoke("prefs_set", { prefs: {
        binary: f.binary.value, models_dir: f.models_dir.value, hf_endpoint: f.hf_endpoint.value,
        hf_token: token === "" ? null : token, remote_url: f.remote_url.value,
        agent_cwd: S.prefs.agent_cwd, stop_on_quit: f.stop_on_quit.checked } }), "Saved.");
      this.show();
    });
    $("[data-act=quit]", this.el).addEventListener("click", () => invoke("quit"));
  },
};

const PAGES = { server: serverPage, models: modelsPage, settings: settingsPage, agents: agentsPage, logs: logsPage, prefs: prefsPage };

document.addEventListener("keydown", (e) => {
  if ((e.metaKey || e.ctrlKey) && /^[1-5]$/.test(e.key)) {
    go(["server", "models", "settings", "agents", "logs"][Number(e.key) - 1]);
    e.preventDefault();
  }
});
document.addEventListener("visibilitychange", () => { if (!document.hidden) tick(); });
setInterval(() => { if (!document.hidden) tick(); }, 1000);
go("server");
tick();
