"use strict";

/* The phone page. In the Android app the webview talks to the Rust side,
   which holds the token; in a phone browser the page is served by the shared
   server itself, keeps the token in localStorage and sends it as a bearer
   token. Everything below the transports is the same for both. */
(() => {
  const { esc, render, splitThink } = window.chatCore;
  const $ = (s) => document.querySelector(s);
  const core = window.__TAURI__ && window.__TAURI__.core;
  const native = !!core;
  const errText = (e) => (typeof e === "string" ? e : (e && e.message) || String(e));

  const store = {
    get(k) { try { return localStorage.getItem(k); } catch { return null; } },
    set(k, v) { try { localStorage.setItem(k, v); } catch { /* storage may be off */ } },
    del(k) { try { localStorage.removeItem(k); } catch { /* storage may be off */ } },
  };
  const TOKEN = "tachyon.token";
  const CHAT = "tachyon.chat";
  const PREFS = "tachyon.prefs";

  /* An address with the token in its fragment, as the QR code of the sharing
     app has it, or just an address. */
  function parseLink(text) {
    const t = String(text || "").trim();
    const m = t.match(/#(?:[^#]*&)?token=([^&\s]+)/);
    let token = "";
    if (m) { try { token = decodeURIComponent(m[1]); } catch { token = m[1]; } }
    return { url: t.replace(/#.*$/, ""), token };
  }

  function parseMetrics(text) {
    const out = {};
    for (const line of String(text || "").split("\n")) {
      if (!line || line[0] === "#") continue;
      const i = line.lastIndexOf(" ");
      if (i < 0) continue;
      const v = Number(line.slice(i + 1));
      if (Number.isFinite(v)) out[line.slice(0, i).split("{")[0].trim()] = v;
    }
    return out;
  }

  /* ---- transports ---- */

  function nativeTransport() {
    const inv = core.invoke;
    return {
      link: () => inv("phone_link"),
      connect: ({ url, token, name }) => inv("phone_connect", { url, token, name }),
      forget: () => inv("phone_forget"),
      find: () => inv("phone_find"),
      get: (path) => inv("phone_get", { path }),
      stop: (id) => inv("phone_stop", { id }),
      async chat(req, on) {
        const ch = new core.Channel();
        ch.onmessage = on;
        await inv("phone_chat", { req, onEvent: ch });
      },
    };
  }

  function webTransport() {
    const base = location.origin;
    const token = () => store.get(TOKEN) || "";
    const auth = (t) => ({ Authorization: `Bearer ${t}` });
    const aborts = new Map();
    const fail = async (r) => {
      const j = await r.json().catch(() => null);
      return (j && j.error && j.error.message) || `The server answered ${r.status}.`;
    };
    return {
      async link() { return token() ? { name: location.host, base } : null; },
      async connect({ token: t }) {
        t = String(t || "").trim();
        if (!t) throw "Enter the token shown by the sharing app.";
        let r;
        try { r = await fetch("/v1/models", { headers: auth(t) }); } catch { throw `Cannot reach ${base}.`; }
        if (r.status === 401) throw "The server refused the token. Use the current token of the sharing app.";
        if (!r.ok) throw await fail(r);
        store.set(TOKEN, t);
        return { name: location.host, base };
      },
      async forget() { store.del(TOKEN); },
      async find() { return []; },
      async get(path) {
        const r = await fetch(path, { headers: auth(token()) });
        return { status: r.status, body: await r.text() };
      },
      stop(id) { const c = aborts.get(id); if (c) c.abort(); return Promise.resolve(); },
      async chat(req, on) {
        const ctl = new AbortController();
        aborts.set(req.id, ctl);
        const t0 = performance.now();
        let first = null, last = null, chunks = 0, completion = null;
        try {
          const body = { model: req.model, messages: req.messages, stream: true, stream_options: { include_usage: true } };
          if (req.reasoning) body.reasoning_effort = req.reasoning;
          if (req.temperature != null) body.temperature = req.temperature;
          if (req.max_tokens) body.max_tokens = req.max_tokens;
          const r = await fetch("/v1/chat/completions", {
            method: "POST",
            headers: { ...auth(token()), "Content-Type": "application/json" },
            body: JSON.stringify(body),
            signal: ctl.signal,
          });
          if (!r.ok) throw await fail(r);
          const reader = r.body.getReader();
          const dec = new TextDecoder();
          let buf = "";
          const line = (l) => {
            if (!l.startsWith("data:")) return;
            const data = l.slice(5).trim();
            if (data === "[DONE]") return;
            let v;
            try { v = JSON.parse(data); } catch { return; }
            if (v.error) throw v.error.message || "The server reported an error.";
            const d = (v.choices && v.choices[0] && v.choices[0].delta) || {};
            const content = d.content || "";
            const reasoning = d.reasoning_content || d.reasoning || "";
            if (content || reasoning) {
              const now = performance.now() - t0;
              if (first === null) first = now;
              last = now;
              chunks += 1;
              on({ kind: "delta", content, reasoning });
            } else if (v.usage && v.usage.completion_tokens != null) {
              completion = v.usage.completion_tokens;
            }
          };
          for (;;) {
            const { done, value } = await reader.read();
            if (done) break;
            buf += dec.decode(value, { stream: true });
            let i;
            while ((i = buf.indexOf("\n")) >= 0) {
              line(buf.slice(0, i).trimEnd());
              buf = buf.slice(i + 1);
            }
          }
        } catch (e) {
          if (!ctl.signal.aborted) on({ kind: "error", message: errText(e) });
        } finally {
          aborts.delete(req.id);
        }
        const tokens = completion != null ? completion : chunks;
        const span = first !== null && last !== null ? (last - first) / 1000 : 0;
        on({ kind: "done", tokens, ms: Math.round(performance.now() - t0), ttft_ms: first === null ? null : Math.round(first), tps: tokens > 1 && span > 0 ? (tokens - 1) / span : null });
      },
    };
  }

  /* The model on the phone itself; only the Android app has it. */
  function localTransport() {
    const inv = core.invoke;
    return {
      local: true,
      stop: (id) => inv("phone_stop", { id }),
      async chat(req, on) {
        const ch = new core.Channel();
        ch.onmessage = on;
        const { id, messages, temperature, max_tokens, reasoning } = req;
        await inv("phone_local_chat", { req: { id, messages, temperature, max_tokens, reasoning }, onEvent: ch });
      },
    };
  }

  const remote = native ? nativeTransport() : webTransport();
  const local = native ? localTransport() : null;
  let api = remote;

  /* ---- state ---- */

  const S = {
    link: null,
    mode: "remote",
    view: "connect",
    model: "",
    msgs: [],
    busy: false,
    chatId: 0,
    prefs: { effort: "", keep: false, mode: "" },
    pick: null,
    health: "checking",
    metrics: {},
    timer: 0,
  };
  try { Object.assign(S.prefs, JSON.parse(store.get(PREFS) || "{}")); } catch { /* defaults */ }

  /* ---- shell ---- */

  const views = { connect: $("#view-connect"), chat: $("#view-chat"), status: $("#view-status") };
  let toastTimer = 0;
  function toast(text) {
    const t = $("#toast");
    t.textContent = text;
    t.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { t.hidden = true; }, 2600);
  }

  function setChip(kind, text) {
    const chip = $("#chip");
    chip.hidden = !S.link;
    chip.className = `chip ${kind}`;
    $("#chip-text").textContent = text;
  }

  function show(view) {
    S.view = view;
    for (const [k, el] of Object.entries(views)) el.hidden = k !== view;
    const linked = view !== "connect";
    $("#tabs").hidden = !linked;
    document.body.classList.toggle("no-tabs", !linked);
    $("#menu-btn").hidden = !linked;
    $("#chip").hidden = !linked;
    $("#subtitle").textContent = linked && S.link ? S.link.name : "";
    document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("on", t.dataset.view === view));
    if (view === "chat") { scrollEnd(true); }
    schedule(0);
  }

  /* ---- connect ---- */

  function showError(text) {
    const e = $("#connect-error");
    e.textContent = text || "";
    e.hidden = !text;
  }

  function openConnect(message) {
    $("#connect-title").textContent = native ? "Connect to a Mac" : "Enter the token";
    $("#connect-hint").textContent = native
      ? "On the Mac, turn on Share on the network in Tachyon's preferences. Scan its QR code, or copy the address and the token."
      : `This page is served by ${location.host}. Scan the QR code shown by Tachyon on the Mac, or paste the token.`;
    $("#addr-row").hidden = !native;
    $("#scan").hidden = !native;
    $("#found-box").hidden = !native;
    $("#token").value = "";
    showError(message);
    show("connect");
    if (native) { find(); localRefresh(); }
  }

  async function find() {
    const box = $("#found");
    box.innerHTML = `<div class="muted small">Looking for servers...</div>`;
    let list = [];
    try { list = await api.find(); } catch (e) {
      box.innerHTML = `<div class="muted small">${esc(errText(e))} Enter the address by hand.</div>`;
      return;
    }
    S.found = list;
    box.innerHTML = list.map((f, i) => `<button type="button" class="item" data-i="${i}"><span><b>${esc(f.name)}</b><small>${esc(f.base.replace(/^http:\/\//, ""))}${f.model ? ` - ${esc(f.model)}` : ""}</small></span></button>`).join("")
      || `<div class="muted small">No shared servers found. Enter the address by hand; on a phone emulator the Mac is 10.0.2.2.</div>`;
  }

  async function connect(url, token) {
    const btn = $("#connect-btn");
    btn.disabled = true;
    btn.textContent = "Connecting...";
    showError("");
    try {
      const name = S.pick && `http://${url}` === S.pick.base ? S.pick.name : undefined;
      S.link = await api.connect({ url, token, name });
      S.model = "";
      enter();
    } catch (e) {
      showError(errText(e));
    } finally {
      btn.disabled = false;
      btn.textContent = "Connect";
    }
  }

  $("#connect-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const p = parseLink($("#addr").value);
    connect(p.url, $("#token").value.trim() || p.token);
  });
  $("#addr").addEventListener("input", () => {
    const p = parseLink($("#addr").value);
    if (p.token) { $("#addr").value = p.url; $("#token").value = p.token; }
  });
  $("#found").addEventListener("click", (e) => {
    const b = e.target.closest(".item");
    if (!b) return;
    S.pick = S.found[Number(b.dataset.i)];
    $("#addr").value = S.pick.base.replace(/^http:\/\//, "");
    $("#token").focus();
  });
  $("#rescan").addEventListener("click", find);

  $("#scan").addEventListener("click", async () => {
    const plugin = (cmd, args) => core.invoke(`plugin:barcode-scanner|${cmd}`, args);
    try {
      let st = await plugin("check_permissions");
      if ((st && st.camera) !== "granted") st = await plugin("request_permissions");
      if ((st && st.camera) !== "granted") { showError("The camera is needed to scan the QR code."); return; }
      const r = await plugin("scan", { formats: ["QR_CODE"], windowed: false });
      const p = parseLink(r && r.content);
      if (!p.url) { showError("That code is not a Tachyon address."); return; }
      $("#addr").value = p.url.replace(/^http:\/\//, "");
      $("#token").value = p.token;
      S.pick = null;
      if (p.token) connect($("#addr").value, p.token);
      else $("#token").focus();
    } catch (e) {
      const t = errText(e);
      if (!/cancel/i.test(t)) showError(t);
    }
  });

  /* ---- chat ---- */

  const log = $("#log");
  const input = $("#input");

  function bubble(m, live) {
    if (m.role === "user") return esc(m.content);
    if (live && !m.content && !m.reasoning && m.status) return `<span class="status-line">${esc(m.status)}</span>`;
    const sp = splitThink(m.content);
    const reasoning = [m.reasoning, sp.think].filter(Boolean).join("\n");
    let h = "";
    if (reasoning) h += `<details class="think"${live && !sp.answer ? " open" : ""}><summary>Thinking</summary><div>${esc(reasoning)}</div></details>`;
    h += render(sp.answer);
    if (m.error) h += `<div class="error">${esc(m.error)}</div>`;
    if (m.stats && !live) {
      const s = m.stats;
      h += `<div class="stats">${[s.tokens != null ? `${s.tokens} tokens` : "", s.tps ? `${s.tps.toFixed(1)} tok/s` : "", s.ttft_ms != null ? `first token ${s.ttft_ms} ms` : ""].filter(Boolean).join(", ")}</div>`;
    }
    return h;
  }

  function msgEl(m, live) {
    const el = document.createElement("div");
    el.className = `msg ${m.role === "user" ? "user" : "bot"}${m.error && !m.content ? " err" : ""}${live ? " cursor" : ""}`;
    el.innerHTML = bubble(m, live);
    return el;
  }

  function renderLog() {
    log.replaceChildren();
    if (!S.msgs.length) {
      const e = document.createElement("div");
      e.className = "empty";
      e.textContent = S.mode === "local"
        ? `Ask ${S.model || "the model"} anything. It runs on this phone, without a network.`
        : S.model ? `Ask ${S.model} anything. It runs on ${S.link ? S.link.name : "the Mac"}.` : "Ask anything.";
      log.append(e);
      return;
    }
    S.msgs.forEach((m, i) => log.append(msgEl(m, S.busy && i === S.msgs.length - 1)));
  }

  function nearEnd() { return log.scrollHeight - log.scrollTop - log.clientHeight < 90; }
  function scrollEnd(force) { if (force || nearEnd()) requestAnimationFrame(() => { log.scrollTop = log.scrollHeight; }); }

  let frame = 0;
  function paintLast() {
    if (frame) return;
    frame = requestAnimationFrame(() => {
      frame = 0;
      const last = log.lastElementChild;
      const m = S.msgs[S.msgs.length - 1];
      if (!last || !m) return;
      const stick = nearEnd();
      last.innerHTML = bubble(m, S.busy);
      last.classList.toggle("cursor", S.busy);
      if (stick) log.scrollTop = log.scrollHeight;
    });
  }

  function persist() {
    if (S.prefs.keep) store.set(CHAT, JSON.stringify(S.msgs.slice(-60)));
    else store.del(CHAT);
  }

  function setBusy(on) {
    S.busy = on;
    $("#composer").classList.toggle("busy", on);
    $("#send").setAttribute("aria-label", on ? "Stop" : "Send");
  }

  async function send(text) {
    S.msgs.push({ role: "user", content: text });
    const bot = { role: "assistant", content: "", reasoning: "" };
    S.msgs.push(bot);
    const id = Date.now();
    S.chatId = id;
    setBusy(true);
    renderLog();
    scrollEnd(true);
    const wire = S.msgs.slice(0, -1).map((m) => ({ role: m.role, content: m.role === "user" ? m.content : splitThink(m.content).answer })).filter((m) => m.content);
    const req = { id, model: S.model || undefined, messages: wire, reasoning: S.prefs.effort || undefined };
    try {
      await api.chat(req, (e) => {
        if (e.kind === "delta") { bot.content += e.content || ""; bot.reasoning += e.reasoning || ""; paintLast(); }
        else if (e.kind === "status") { bot.status = e.text; paintLast(); }
        else if (e.kind === "done") bot.stats = e;
        else if (e.kind === "error") bot.error = e.message;
      });
    } catch (e) {
      bot.error = errText(e);
    }
    setBusy(false);
    delete bot.status;
    if (!bot.content && !bot.reasoning && !bot.error) bot.error = S.mode === "local" ? "The model gave no answer." : "The server sent no answer.";
    persist();
    renderLog();
    scrollEnd(false);
    if (bot.error && /refused the token/i.test(bot.error)) tokenRefused();
  }

  $("#composer").addEventListener("submit", (e) => {
    e.preventDefault();
    if (S.busy) { api.stop(S.chatId); return; }
    const text = input.value.trim();
    if (!text) return;
    input.value = "";
    grow();
    send(text);
  });
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); $("#composer").requestSubmit(); }
  });
  function grow() { input.style.height = "auto"; input.style.height = `${Math.min(input.scrollHeight, window.innerHeight * 0.4)}px`; }
  input.addEventListener("input", grow);

  function copyText(text) {
    if (navigator.clipboard && window.isSecureContext) return navigator.clipboard.writeText(text);
    const t = document.createElement("textarea");
    t.value = text;
    t.className = "offscreen";
    document.body.append(t);
    t.select();
    try { document.execCommand("copy"); } finally { t.remove(); }
    return Promise.resolve();
  }
  log.addEventListener("click", (e) => {
    const b = e.target.closest("[data-act='copy-code']");
    if (!b) return;
    const pre = b.closest(".md-code").querySelector("pre");
    copyText(pre.textContent).then(() => toast("Copied"), () => toast("Cannot copy here"));
  });

  /* ---- status ---- */

  const fmt = (v, f) => (v == null || !Number.isFinite(v) ? "-" : f(v));

  function paintStatus() {
    const isLocal = S.mode === "local";
    $("#st-metrics").hidden = isLocal;
    $("#st-local").hidden = !isLocal;
    $("#st-base-label").textContent = isLocal ? "Runs on" : "Server";
    if (isLocal) { paintLocalStatus(); return; }
    const m = S.metrics;
    $("#m-tps").textContent = fmt(m.tachyon_itl_ms > 0 ? 1000 / m.tachyon_itl_ms : null, (v) => v.toFixed(1));
    $("#m-ttft").textContent = fmt(m.tachyon_ttft_ms > 0 ? m.tachyon_ttft_ms : null, (v) => Math.round(v));
    $("#m-queue").textContent = fmt(m.tachyon_queue_depth, (v) => Math.round(v));
    $("#m-kv").textContent = fmt(m.tachyon_kv_occupancy_ratio, (v) => `${Math.round(v * 100)}%`);
    $("#m-prefix").textContent = fmt(m.tachyon_prefix_hit_ratio, (v) => `${Math.round(v * 100)}%`);
    $("#m-swap").textContent = fmt(m.tachyon_swap_bytes, (v) => (v / 1e9).toFixed(1));
    $("#st-model").textContent = S.model || "-";
    $("#st-base").textContent = S.link ? S.link.base.replace(/^https?:\/\//, "") : "-";
  }

  const STATES = {
    ready: ["ok", "Ready", "Ready"],
    idle: ["ok", "Ready", "Ready; the model loads with the first message"],
    nomodel: ["err", "No model", "The model is not on the phone"],
    busy: ["warn", "Working", "Answering"],
    loading: ["warn", "Loading", "Loading the model"],
    stopped: ["err", "Stopped", "The server is not running"],
    dead: ["err", "Engine down", "The engine stopped"],
    offline: ["err", "Offline", "Cannot reach the Mac"],
    auth: ["err", "Token", "The token was refused"],
    checking: ["", "Checking", "Checking"],
  };

  function setHealth(h) {
    S.health = h;
    const [kind, chip, long] = STATES[h] || STATES.checking;
    setChip(kind, chip);
    const st = $("#st-state");
    st.textContent = long;
    st.className = kind;
  }

  async function tick() {
    if (!S.link || document.hidden) return;
    if (S.mode === "local") { await localTick(); return; }
    let h = "offline";
    try {
      const r = await api.get("/ready");
      if (r.status === 200) h = "ready";
      else if (r.status === 502) h = "stopped";
      else if (r.status === 401) h = "auth";
      else if (r.status === 503) h = /engine_dead/.test(r.body) ? "dead" : "loading";
      else h = "offline";
    } catch { h = "offline"; }
    setHealth(h);
    if (h === "auth") { tokenRefused(); return; }
    if (h === "ready" || h === "loading") {
      try {
        const m = await api.get("/metrics");
        if (m.status === 200) S.metrics = parseMetrics(m.body);
        if (!S.model) {
          const r = await api.get("/v1/models");
          if (r.status === 200) {
            S.model = (JSON.parse(r.body).data || [{}])[0].id || "";
            if (!S.msgs.length) renderLog();
          }
        }
      } catch { /* the next tick tries again */ }
    } else {
      S.metrics = {};
    }
    paintStatus();
  }

  function schedule(ms) {
    clearTimeout(S.timer);
    if (!S.link) return;
    S.timer = setTimeout(async () => {
      await tick();
      schedule(S.view === "status" ? 2500 : 8000);
    }, ms);
  }
  document.addEventListener("visibilitychange", () => { if (!document.hidden) schedule(0); });

  /* ---- menu ---- */

  const menu = $("#menu");
  let armed = false;
  $("#menu-btn").addEventListener("click", () => {
    $("#effort").value = S.prefs.effort;
    $("#keep").checked = S.prefs.keep;
    const isLocal = S.mode === "local";
    $("#menu-server-title").textContent = isLocal ? "This phone" : "Server";
    $("#menu-server").textContent = isLocal
      ? localWhere()
      : S.link ? `${S.link.name} - ${S.link.base.replace(/^https?:\/\//, "")}` : "";
    armed = false;
    $("#forget").textContent = "Disconnect";
    $("#forget").hidden = isLocal;
    const sw = $("#switch");
    sw.hidden = !native || !(isLocal || (L.state && L.state.built));
    sw.textContent = isLocal ? (L.remote ? `Use ${L.remote.name}` : "Connect to a Mac") : "Run on this phone";
    menu.showModal();
  });
  const savePrefs = () => store.set(PREFS, JSON.stringify(S.prefs));
  $("#effort").addEventListener("change", () => { S.prefs.effort = $("#effort").value; savePrefs(); });
  $("#keep").addEventListener("change", () => { S.prefs.keep = $("#keep").checked; savePrefs(); persist(); });
  menu.addEventListener("close", () => {
    if (menu.returnValue === "clear" && !S.busy) { S.msgs = []; persist(); renderLog(); }
    menu.returnValue = "";
  });
  $("#switch").addEventListener("click", async () => {
    menu.close();
    if (S.busy) return;
    if (S.mode === "local") { await leaveLocal(); return; }
    await localRefresh();
    if (L.state && L.state.ready && !L.state.problem) { enterLocal(); return; }
    L.remote = S.link;
    clearTimeout(S.timer);
    S.link = null;
    S.msgs = [];
    persist();
    openConnect();
  });
  $("#forget").addEventListener("click", async () => {
    if (!armed) { armed = true; $("#forget").textContent = "Tap again to disconnect"; return; }
    menu.close();
    await api.forget();
    leave();
  });

  document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => show(t.dataset.view)));

  /* ---- this phone ---- */

  const L = { state: null, armed: false, remote: null };
  const gb = (b) => (b / 1e9).toFixed(1);

  function localError(text) {
    const e = $("#local-error");
    e.textContent = text || "";
    e.hidden = !text;
  }

  function deviceLabel(name) {
    if (!name || name === "auto") {
      const kinds = L.state ? L.state.devices.map((d) => d.kind) : [];
      return kinds.includes("npu") ? "Fastest: NPU"
        : kinds.some((k) => k !== "cpu") ? "Fastest: CPU answers, GPU reads long prompts" : "CPU";
    }
    if (name === "CPU") return "CPU";
    const d = L.state && L.state.devices.find((x) => x.name === name);
    return d ? `${d.kind === "npu" ? "NPU" : "GPU"} - ${d.description}` : name;
  }

  function unitOf(device) {
    return device === "CPU" ? "CPU" : device.startsWith("HTP") ? "NPU" : "GPU";
  }

  function runsOn(st) {
    if (!st.loaded) return deviceLabel(st.backend);
    if (st.prefill) return "CPU, GPU for long prompts";
    if (st.backend === "auto" && st.loaded === "CPU" && !st.prefill_problem) return "CPU (GPU still loading)";
    return deviceLabel(st.loaded);
  }

  function localWhere() {
    const st = L.state;
    return st ? `${st.model} on ${runsOn(st)}` : "";
  }

  async function localRefresh() {
    if (!native) return null;
    try { L.state = await core.invoke("phone_local_state"); } catch { L.state = null; }
    paintLocalCard();
    return L.state;
  }

  function paintLocalCard() {
    const st = L.state;
    const card = $("#local-card");
    card.hidden = !st || !st.built;
    if (card.hidden) return;
    $("#local-hint").textContent = st.problem
      || `${st.model} answers on the phone's ${st.devices.some((d) => d.kind === "npu") ? "NPU, GPU" : "GPU"} or CPU, without a computer and, once downloaded, without a network. The model takes ${gb(st.bytes)} GB.`;
    const sel = $("#local-backend");
    const opts = ["auto", ...st.devices.map((d) => d.name)];
    sel.innerHTML = opts.map((v) => `<option value="${esc(v)}">${esc(deviceLabel(v))}</option>`).join("");
    sel.value = opts.includes(st.backend) ? st.backend : "auto";
    $("#local-backend-row").hidden = !!st.problem || st.devices.length < 2;
    const partial = st.have > 0 && !st.ready;
    $("#local-progress").hidden = !(st.downloading || partial);
    $("#local-bar").style.width = `${Math.min(100, (st.have / st.bytes) * 100).toFixed(1)}%`;
    $("#local-note").textContent = st.ready ? "Downloaded"
      : st.downloading ? `${gb(st.have)} of ${gb(st.bytes)} GB`
      : partial ? `Paused at ${gb(st.have)} of ${gb(st.bytes)} GB` : "";
    const go = $("#local-go");
    go.disabled = !!st.problem;
    go.textContent = st.ready ? "Start" : st.downloading ? "Pause" : partial ? "Resume" : "Download";
    const del = $("#local-delete");
    del.hidden = st.downloading || !(st.ready || partial);
    if (del.hidden) L.armed = false;
    del.textContent = L.armed ? "Tap again to delete" : "Delete";
  }

  $("#local-go").addEventListener("click", async () => {
    const st = L.state;
    if (!st) return;
    if (st.ready) { enterLocal(); return; }
    if (st.downloading) { await core.invoke("phone_local_cancel").catch(() => {}); return; }
    localError("");
    const ch = new core.Channel();
    ch.onmessage = (p) => { if (L.state) { L.state.have = p.have; L.state.downloading = true; paintLocalCard(); } };
    st.downloading = true;
    paintLocalCard();
    try { await core.invoke("phone_local_download", { onEvent: ch }); } catch (e) {
      const t = errText(e);
      if (!/paused/i.test(t)) localError(t);
    }
    await localRefresh();
  });
  $("#local-delete").addEventListener("click", async () => {
    if (!L.armed) { L.armed = true; paintLocalCard(); return; }
    L.armed = false;
    try { await core.invoke("phone_local_delete"); } catch (e) { localError(errText(e)); }
    await localRefresh();
  });
  $("#local-backend").addEventListener("change", async () => {
    try { await core.invoke("phone_local_backend", { backend: $("#local-backend").value }); } catch (e) { localError(errText(e)); }
    await localRefresh();
  });

  function enterLocal() {
    clearTimeout(S.timer);
    S.mode = "local";
    S.prefs.mode = "local";
    savePrefs();
    api = local;
    S.link = { name: "This phone", base: "local" };
    S.model = L.state ? L.state.model : "";
    S.metrics = {};
    S.msgs = [];
    persist();
    enter();
  }

  async function leaveLocal() {
    clearTimeout(S.timer);
    S.mode = "remote";
    S.prefs.mode = "";
    savePrefs();
    api = remote;
    S.msgs = [];
    S.model = "";
    persist();
    try { S.link = await remote.link(); } catch { S.link = null; }
    L.remote = null;
    if (S.link) enter(); else openConnect();
  }

  async function localTick() {
    const st = await localRefresh();
    if (!st || st.problem || !st.ready) setHealth("nomodel");
    else if (S.busy) setHealth("busy");
    else setHealth(st.loaded ? "ready" : "idle");
    paintStatus();
  }

  function paintLocalStatus() {
    const st = L.state;
    const r = st && st.last;
    $("#l-tps").textContent = fmt(r && r.decode_tps, (v) => v.toFixed(1));
    $("#l-pps").textContent = fmt(r && r.prefill_tps, (v) => Math.round(v));
    $("#l-pps-on").textContent = r && r.prompt_device ? `tokens/s on ${unitOf(r.prompt_device)}` : "tokens/s";
    $("#l-ttft").textContent = fmt(r && r.ttft_ms, (v) => Math.round(v));
    $("#l-reused").textContent = fmt(r && r.prompt_tokens ? r.reused / r.prompt_tokens : null, (v) => `${Math.round(v * 100)}%`);
    $("#l-ctx").textContent = fmt(r && r.context ? r.cached / r.context : null, (v) => `${Math.round(v * 100)}%`);
    $("#l-load").textContent = fmt(st && st.load_ms, (v) => (v / 1000).toFixed(1));
    $("#st-model").textContent = (st && st.model) || "-";
    $("#st-base").textContent = st ? runsOn(st) : "-";
  }

  /* ---- flow ---- */

  function enter() {
    renderLog();
    show("chat");
    setHealth("checking");
    schedule(0);
  }

  function leave(message) {
    clearTimeout(S.timer);
    S.link = null;
    S.model = "";
    S.metrics = {};
    S.msgs = [];
    persist();
    openConnect(message);
  }

  async function tokenRefused() {
    await api.forget().catch(() => {});
    leave("The server refused the token. Scan the QR code again or paste the current token.");
  }

  /* A token in the fragment is read once and removed from the address bar. */
  function takeFragment() {
    const p = parseLink(location.hash);
    if (!p.token) return;
    store.set(TOKEN, p.token);
    history.replaceState(null, "", location.pathname + location.search);
  }

  async function start() {
    if (!native) takeFragment();
    if (S.prefs.keep) { try { S.msgs = JSON.parse(store.get(CHAT) || "[]"); } catch { S.msgs = []; } }
    if (native && S.prefs.mode === "local") {
      const st = await localRefresh();
      if (st && st.ready && !st.problem) { enterLocal(); return; }
    }
    try { S.link = await api.link(); } catch { S.link = null; }
    if (!S.link) { openConnect(); return; }
    if (!native) {
      try { await api.connect({ token: store.get(TOKEN) }); } catch (e) {
        if (/refused/.test(errText(e))) { await api.forget(); S.link = null; openConnect(errText(e)); return; }
      }
    }
    enter();
  }

  start();
})();
