"use strict";

/* The phone page. In the Android app the webview talks to the Rust side,
   which holds the token; in a phone browser the page is served by the shared
   server itself, keeps the token in localStorage and sends it as a bearer
   token. Everything below the transports is the same for both. */
(() => {
  const { esc, render, splitThink } = window.chatCore;
  const AC = window.agentCore;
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
      agent: (method, path, body) => inv("phone_agent", { method, path, body: body || null }),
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
      async agent(method, path, body) {
        const headers = auth(token());
        if (body) headers["Content-Type"] = "application/json";
        let r;
        try { r = await fetch(path, { method, headers, body: body ? JSON.stringify(body) : undefined }); } catch { throw `Cannot reach ${base}.`; }
        if (!r.ok) throw await fail(r);
        return r.json();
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
      agent: (method, path, body) => inv("phone_local_agent", { method, path, body: body || null }),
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
    prefs: { effort: "", keep: false, mode: "", temperature: "", maxTokens: "" },
    pick: null,
    health: "checking",
    metrics: {},
    timer: 0,
  };
  try { Object.assign(S.prefs, JSON.parse(store.get(PREFS) || "{}")); } catch { /* defaults */ }

  /* ---- shell ---- */

  const views = { connect: $("#view-connect"), chat: $("#view-chat"), agent: $("#view-agent"), models: $("#view-models"), status: $("#view-status"), setup: $("#view-setup") };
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
    const linked = view !== "connect" && !!S.link;
    $("#tabs").hidden = !linked;
    document.body.classList.toggle("no-tabs", !linked);
    $("#menu-btn").hidden = !linked;
    $("#chip").hidden = !linked;
    $("#models-back").hidden = linked;
    $("#subtitle").textContent = linked ? S.link.name : "";
    document.querySelector(".tab[data-view='models']").hidden = S.mode !== "local";
    document.querySelector(".tab[data-view='agent']").hidden = !api.agent;
    // On the phone's own model the agent is the chat: one with no tool call.
    document.querySelector(".tab[data-view='chat']").hidden = S.mode === "local" && !!api.agent;
    if (S.mode !== "local" && (view === "chat" || view === "agent")) { S.prefs.view = view; savePrefs(); }
    document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("on", t.dataset.view === view));
    if (view === "chat") { scrollEnd(true); }
    if (view === "models") { paintModels(); localRefresh(); voicesRefresh(); }
    if (view === "agent") { agentShow(); tachyState(); }
    if (view === "setup") setupRefresh();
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

  function temperature() {
    const t = S.prefs.temperature === "" ? NaN : Number(S.prefs.temperature);
    return Number.isFinite(t) ? Math.min(2, Math.max(0, t)) : undefined;
  }
  function maxTokens() {
    const n = Math.floor(Number(S.prefs.maxTokens));
    return S.prefs.maxTokens !== "" && n > 0 ? n : undefined;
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
    const req = { id, model: S.model || undefined, messages: wire, reasoning: S.prefs.effort || undefined, temperature: temperature(), max_tokens: maxTokens() };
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
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) return;
    schedule(0);
    // Back from the phone's settings: a switch may be on now.
    if (S.view === "agent") tachyState();
    if (S.view === "setup") setupRefresh();
  });

  /* ---- menu ---- */

  const menu = $("#menu");
  let armed = false;
  $("#menu-btn").addEventListener("click", () => {
    $("#effort").value = S.prefs.effort;
    $("#temperature").value = S.prefs.temperature;
    $("#max-tokens").value = S.prefs.maxTokens;
    $("#keep").checked = S.prefs.keep;
    const isLocal = S.mode === "local";
    $("#menu-chat").hidden = isLocal && !!api.agent;
    $("#menu-setup").hidden = !isLocal;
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
  $("#temperature").addEventListener("change", () => { S.prefs.temperature = $("#temperature").value.trim(); savePrefs(); });
  $("#max-tokens").addEventListener("change", () => { S.prefs.maxTokens = $("#max-tokens").value.trim(); savePrefs(); });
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

  /* ---- agent ----
     A coding agent on the linked computer, through its /agent API: the
     computer runs it in a folder there, this page shows its transcript and
     answers its questions. Sessions live on the computer, so the window and
     this page see the same ones. In local mode the phone runs its own agent
     with its own model and answers the same calls (phone_local_agent). */

  const A = { kinds: null, list: [], active: "", synced: 0, opening: 0, frame: 0, error: "", base: "" };
  const agentLog = $("#agent-log");
  const agentInput = $("#agent-input");

  // Another computer's sessions and agents are not this one's.
  function agentRelink() {
    if (!S.link || A.base === S.link.base) return;
    for (const s of A.list) s.gone = true;
    Object.assign(A, { list: [], active: "", kinds: null, error: "", base: S.link.base });
  }

  async function agentShow() {
    agentRelink();
    if (!A.kinds || A.error) {
      try { A.kinds = await api.agent("GET", "/agent/agents"); A.error = ""; } catch (e) { A.kinds = null; A.error = errText(e); }
    }
    await agentSync();
    agentPaint();
  }

  function agentCurrent() { return A.list.find((s) => s.id === A.active) || null; }

  /* Says whether anything the page shows changed. */
  async function agentSync() {
    if (A.opening || !S.link || !api.agent) return false;
    agentRelink();
    A.synced = Date.now();
    let all;
    try { all = await api.agent("GET", "/agent/sessions"); } catch (e) { const was = A.error; A.error = errText(e); return A.error !== was; }
    let changed = !!A.error;
    A.error = "";
    for (const m of all) {
      const s = A.list.find((x) => x.key === m.key);
      if (s) { if (m.title && m.title !== s.title) { s.title = m.title; changed = true; } continue; }
      agentFollow(agentAdd({ key: m.key, name: m.name, cwd: m.cwd, title: m.title || "Session" }));
      changed = true;
    }
    if (!A.active && A.list.length) { A.active = A.list[0].id; changed = true; }
    return changed;
  }

  function agentAdd({ key = null, name, cwd, title }) {
    const s = { id: key != null ? `k${key}` : `n${Date.now()}`, key, name, cwd, title, st: AC.session(), gone: false, base: A.base };
    A.list.unshift(s);
    A.list.sort((a, b) => (b.key ?? 1e9) - (a.key ?? 1e9));
    return s;
  }

  function agentFollow(s) {
    AC.follow(s.st, (after) => api.agent("GET", `/agent/events?key=${s.key}&after=${after}`), agentSchedule, () => s.gone || !S.link || s.base !== S.link.base);
  }

  function agentSchedule() {
    if (A.frame) return;
    A.frame = requestAnimationFrame(() => { A.frame = 0; if (S.view === "agent") agentPaint(); });
  }

  const optSelects = (s) => (s && !s.st.ended ? s.st.options : []).filter((o) => o.type === "select" && (o.options || []).length > 1);
  const valueName = (o) => ((o.options || []).find((v) => v.value === o.currentValue) || {}).name || o.currentValue || "";
  // Every thinking level, least first (`src/cloud.rs` LEVELS); a model takes some.
  const THINKING = [["off", "Off"], ["on", "On"], ["minimal", "Minimal"], ["low", "Low"], ["medium", "Medium"], ["high", "High"], ["xhigh", "Extra high"], ["max", "Max"]].map(([value, name]) => ({ value, name }));
  const USUAL = ["off", "low", "medium", "high"];
  // `want` as one of `levels`: itself or the nearest, the lower of two as near (`cloud::fit`).
  function fitLevel(want, levels) {
    const rank = (l) => Math.max(0, THINKING.findIndex((t) => t.value === l));
    return levels.reduce((best, l) => {
      if (best == null) return l;
      const d = Math.abs(rank(l) - rank(want)), e = Math.abs(rank(best) - rank(want));
      return d < e || (d === e && rank(l) < rank(best)) ? l : best;
    }, null) ?? "";
  }

  /* Before the first message there is no phone session yet: its choices are
     the phone's models and the level the session will start with. */
  function draftOpts() {
    const st = L.state;
    if (S.mode !== "local" || !st) return [];
    // The levels the chosen model takes: a cloud model's own, the phone's otherwise.
    const levels = (st.cloud || []).find((m) => m.id === st.active)?.levels || USUAL;
    return [
      { id: "model", name: "Model", category: "model", type: "select", currentValue: st.active, options: [...st.models.filter((m) => m.ready), ...(st.cloud || [])].map((m) => ({ value: m.id, name: m.name })) },
      { id: "thinking", name: "Thinking", category: "thought_level", type: "select", currentValue: fitLevel(S.prefs.agentThinking || "off", levels), options: THINKING.filter((t) => levels.includes(t.value)) },
    ].filter((o) => o.options.length > 1);
  }
  const choices = (s) => (s ? optSelects(s) : draftOpts());

  /* The composer's model button: the model, then the thinking level. */
  function pillText(s) {
    const opts = choices(s);
    const model = opts.find((o) => o.category === "model");
    const think = opts.find((o) => o.category === "thought_level");
    const raw = s ? (s.st.agent && s.st.agent.name) || s.name || "" : (L.state && L.state.model) || "";
    const name = model ? valueName(model) : (raw.match(/\(([^)]+)\)\s*$/) || [null, raw])[1];
    return [name, think ? `${think.name} ${valueName(think).toLowerCase()}` : ""].filter(Boolean).join(" · ");
  }

  function agentPaint() {
    const s = agentCurrent();
    const phone = S.mode === "local";
    $("#agent-title-text").textContent = s ? s.title : "New session";
    // A phone session's name ends with its model, which the button shows as it is now.
    const who = s && ((s.st.agent && s.st.agent.name) || s.name);
    $("#agent-title-sub").textContent = s
      ? [s.st.ended ? "Ended" : s.st.busy ? "Working" : phone ? who.replace(/\s*\([^)]*\)\s*$/, "") : who, phone ? "" : s.cwd].filter(Boolean).join(" · ")
      : phone ? "Phone agent" : S.link ? `On ${S.link.name}` : "";
    const pill = $("#agent-model");
    pill.hidden = s ? !!s.st.ended : !draftOpts().length;
    if (!pill.hidden) pill.textContent = pillText(s);
    const u = s && s.st.usage;
    const ctx = $("#agent-ctx");
    ctx.hidden = !(u && u.size);
    if (u && u.size) {
      const pc = Math.min(100, Math.round((100 * u.used) / u.size));
      $("#agent-ctx-fill").style.width = `${pc}%`;
      $("#agent-ctx-text").textContent = `${pc}% of ${AC.kTokens(u.size)}`;
      ctx.classList.toggle("full", pc >= 85);
    }
    $("#agent-composer").classList.toggle("busy", !!(s && s.st.busy && s.key != null));
    if (sheet.open) paintSheet();
    paintQuick();
    const atEnd = agentLog.scrollTop + agentLog.clientHeight >= agentLog.scrollHeight - 80;
    if (!s) {
      agentLog.innerHTML = emptyHtml();
      return;
    }
    // A repaint replaces the log: keep what the reader opened and where they were.
    const opened = new Map([...agentLog.querySelectorAll("details[data-key]")].map((d) => [d.dataset.key, d.open]));
    const top = agentLog.scrollTop;
    agentLog.innerHTML = AC.planHtml(s.st.plan) + AC.html(s.st, s.cwd);
    for (const d of agentLog.querySelectorAll("details[data-key]")) if (opened.has(d.dataset.key) && !d.dataset.key.startsWith("td-")) d.open = opened.get(d.dataset.key);
    agentLog.scrollTop = atEnd ? agentLog.scrollHeight : top;
  }

  function emptyHtml() {
    const k = A.kinds || { agents: [], missing: [] };
    const err = A.error ? `<div class="error" role="alert">${esc(A.error)}</div>` : "";
    const notes = (k.missing || []).map((m) => `<p class="faint small">${esc(m)}</p>`).join("");
    if (S.mode === "local") {
      const n = (S.prefs.agentMcp || "").split("\n").filter((l) => l.trim()).length;
      const tries = ["What can you do?", "Where am I, and how is the battery?", "Read a web page and sum it up", "Make a shopping list in a file"];
      return `<div class="agent-empty">
        <div class="agent-hello">What should I do?</div>
        <p class="muted small">Runs on this phone with ${esc((L.state && L.state.model) || "the model from the Models tab")}: files in its own folder, web pages, a calculator and JavaScript, the phone's location, battery and speech${n ? `, and ${n} MCP server${n > 1 ? "s" : ""}` : ""}. It asks before a web page, an MCP tool, the location or a deletion.</p>
        ${err}${notes}
        <div class="agent-suggest">${tries.map((t) => `<button type="button" class="pill" data-say="${esc(t)}">${esc(t)}</button>`).join("")}</div>
        ${A.tachy == null ? "" : `<div class="tachy-card">
          <div class="tachy-face" aria-hidden="true"></div>
          <div class="tachy-text"><b>Tachy</b><p class="muted small">${A.tachy
            ? "Floats over your apps: tap it and ask, or have it do something on the phone. It sees the screen and taps and types, asking first."
            : "A bubble over your apps that sees the screen and taps, types and scrolls for you. Turn on Tachy in the phone's Accessibility settings."}</p></div>
          <button type="button" class="pill" data-tachy="${A.tachy ? "show" : "setup"}">${A.tachy ? "Show" : "Turn on"}</button>
        </div>`}
      </div>`;
    }
    const choice = S.prefs.agent || (k.agents[0] && k.agents[0].id) || "";
    return `<div class="agent-empty">
        <div class="agent-hello">What should the agent do?</div>
        <p class="muted small">It runs on ${esc(S.link ? S.link.name : "the computer")}, in a folder there: reads and edits files and runs commands with the model the computer serves. It asks here before a shell command; edits show up as diffs.</p>
        ${err}
        ${k.agents.length ? `<label><span class="label">Agent</span><select id="agent-kind">${k.agents.map((a) => `<option value="${esc(a.id)}"${a.id === choice ? " selected" : ""}>${esc(a.name)}</option>`).join("")}</select></label>
        <label><span class="label">Folder on the computer</span><input id="agent-cwd" autocapitalize="none" autocorrect="off" spellcheck="false" placeholder="${esc(k.cwd || "home folder")}" value="${esc(S.prefs.agentCwd || "")}"></label>` : ""}
        ${notes}
      </div>`;
  }

  /* Over the composer, from its model button: each of the session's
     choices (the phone's models, how long it thinks) as buttons, one tap each. */
  const quick = $("#agent-quick");
  function paintQuick() {
    if (quick.hidden) return;
    const opts = choices(agentCurrent());
    if (!opts.length) { quick.hidden = true; return; }
    // Every event repaints the page: rewriting the same buttons would drop a tap in progress.
    const html = opts.map((o) => `<div class="quick-group${o.category === "model" ? " list" : ""}" role="group" aria-label="${esc(o.name)}">
        <span class="label">${esc(o.name)}</span>
        <div class="quick-choices">${o.options.map((v) => `<button type="button" class="quick-choice" data-opt="${esc(o.id)}" data-val="${esc(v.value)}" aria-pressed="${v.value === o.currentValue}">${esc(v.name)}</button>`).join("")}</div>
      </div>`).join("");
    if (html !== quick.dataset.html) { quick.innerHTML = html; quick.dataset.html = html; }
  }
  quick.addEventListener("click", (e) => {
    const b = e.target.closest("[data-opt]");
    const s = agentCurrent();
    if (!b || b.getAttribute("aria-pressed") === "true") return;
    for (const x of quick.querySelectorAll(`[data-opt="${CSS.escape(b.dataset.opt)}"]`)) x.setAttribute("aria-pressed", String(x === b));
    // Shown before the agent agrees: the next paint draws what it answered.
    quick.dataset.html = "";
    choose(s, b.dataset.opt, b.dataset.val);
  });
  async function choose(s, opt, value) {
    if (opt === "thinking" && S.mode === "local") { S.prefs.agentThinking = value; savePrefs(); }
    if (s) await setOption(s, opt, value);
    else if (opt === "model") {
      try { await core.invoke("phone_local_use", { id: value }); } catch (err) { toast(errText(err)); }
    }
    if (opt === "model" && S.mode === "local") await localRefresh();
    agentPaint();
  }
  // The path, not the target: a choice repaints the panel and drops the button it was.
  document.addEventListener("click", (e) => {
    if (!quick.hidden && !e.composedPath().some((n) => n === quick || n === $("#agent-model"))) quick.hidden = true;
  });

  /* The sheet behind the session title: the sessions, this one's options,
     the phone agent's MCP servers, End. */
  const sheet = $("#agent-sheet");
  function paintSheet() {
    const s = agentCurrent();
    const row = (id, title, sub) => `<button type="button" class="item session${id === (s ? s.id : "") ? " on" : ""}" data-sid="${esc(id)}"><span class="session-text"><b>${esc(title)}</b>${sub ? `<span class="faint">${esc(sub)}</span>` : ""}</span></button>`;
    $("#agent-sessions").innerHTML = row("", "New session", "")
      + A.list.map((x) => row(x.id, x.title, [x.st.ended ? "Ended" : x.st.busy ? "Working" : "Open", (x.st.agent && x.st.agent.name) || x.name].join(" · "))).join("");
    $("#agent-sheet-opts").innerHTML = optSelects(s).map((o) => `<label><span class="label">${esc(o.name)}</span><select data-opt="${esc(o.id)}">${o.options.map((v) => `<option value="${esc(v.value)}"${v.value === o.currentValue ? " selected" : ""}>${esc(v.name)}</option>`).join("")}</select></label>`).join("");
    $("#agent-mcp-row").hidden = S.mode !== "local";
    const end = $("#agent-end");
    end.hidden = !s || s.key == null;
    end.textContent = s && s.st.ended ? "Remove this session" : "End this session";
  }

  async function setOption(s, opt, value) {
    try {
      const opts = await api.agent("POST", "/agent/option", { key: s.key, option: opt, value });
      if (Array.isArray(opts)) s.st.options = opts;
    } catch (err) { toast(errText(err)); }
    agentPaint();
  }

  async function agentOpen() {
    const k = A.kinds;
    if (!k || !k.agents.length) throw new Error(A.error || "No agent to run on the computer.");
    const phone = S.mode === "local";
    const agent = phone ? k.agents[0].id : ($("#agent-kind") && $("#agent-kind").value) || S.prefs.agent || k.agents[0].id;
    const cwd = phone ? "" : $("#agent-cwd") ? $("#agent-cwd").value.trim() : S.prefs.agentCwd || "";
    if (!phone) {
      S.prefs.agent = agent;
      S.prefs.agentCwd = cwd;
      savePrefs();
    }
    const extra = phone ? { mcp: (S.prefs.agentMcp || "").split("\n").map((l) => l.trim()).filter(Boolean), now: new Date().toString(), thinking: S.prefs.agentThinking || "off" } : {};
    const name = (k.agents.find((a) => a.id === agent) || {}).name || agent;
    const s = agentAdd({ name, cwd: cwd || k.cwd || "~", title: "New session" });
    s.st.busy = true;
    s.st.status = phone ? `Starting ${name}` : `Starting ${name}; a stopped server loads the model first`;
    A.active = s.id;
    agentPaint();
    A.opening += 1;
    try {
      let out = await api.agent("POST", "/agent/open", { agent, cwd: cwd || null, ...extra });
      if (out.confirm) {
        if (!confirm(out.confirm)) throw new Error("Not started.");
        out = await api.agent("POST", "/agent/open", { agent, cwd: cwd || null, trust: true, ...extra });
      }
      Object.assign(s, { key: out.key, id: `k${out.key}`, cwd: out.cwd });
      A.active = s.id;
      s.st.status = "";
      agentFollow(s);
      return s;
    } catch (e) {
      s.st.busy = false;
      s.st.ended = { code: null, stderr: "" };
      s.st.items.push({ type: "note", level: "err", text: errText(e) });
      throw e;
    } finally {
      A.opening -= 1;
      agentPaint();
    }
  }

  async function agentSend(text) {
    let s = agentCurrent();
    try { if (!s || s.st.ended) s = await agentOpen(); } catch { return; }
    if (s.title === "New session") s.title = text.replace(/\s+/g, " ").slice(0, 48);
    s.st.busy = true;
    agentPaint();
    try { await api.agent("POST", "/agent/prompt", { key: s.key, text }); } catch (e) {
      s.st.busy = false;
      s.st.items.push({ type: "note", level: "err", text: errText(e) });
      agentPaint();
    }
  }

  $("#agent-composer").addEventListener("submit", (e) => {
    e.preventDefault();
    const s = agentCurrent();
    if (s && s.st.busy && s.key != null) { api.agent("POST", "/agent/cancel", { key: s.key }).catch((err) => toast(errText(err))); return; }
    const text = agentInput.value.trim();
    if (!text) return;
    agentInput.value = "";
    agentGrow();
    agentSend(text);
  });
  /* Talk: a voice conversation with OpenAI's realtime model (`ui/realtime.js`)
     on this phone's own OpenAI key, from the chat or the agent. No sheet: the
     wave button lights up, its bars move with the voices, and a second tap ends
     it; the input's placeholder says what it does. In the chat the words land
     as messages and the chat on screen is its context. In the agent the voice
     is the agent's: what needs doing it hands to the session on screen
     (`ask_agent`), whose model and tools do it there, and it says the answer. */
  const T = { session: null, state: "", ready: false, level: 0, holders: new Map() };
  // How far each bar of the wave may grow: the short outer ones most.
  const BAR_MAX = [2.6, 1.6, 1.25, 1.6, 2.6];
  async function talkReady() {
    if (!native || !window.Realtime) return;
    try { T.ready = !!(await core.invoke("cloud_state")).talk?.ready; } catch { T.ready = false; }
    talkPaint();
  }
  function talkPaint() {
    const on = !!T.state;
    document.querySelectorAll("[data-talk]").forEach((b) => {
      b.hidden = !T.ready && !on;
      b.classList.toggle("on", on);
      b.setAttribute("aria-pressed", String(on));
      b.setAttribute("aria-label", on ? `End the voice conversation (${T.state.toLowerCase()})` : "Talk by voice");
      if (!on) b.querySelectorAll("path").forEach((p) => { p.style.transform = ""; });
    });
    for (const el of [input, agentInput]) {
      if (on && !T.holders.has(el)) T.holders.set(el, el.placeholder);
      if (on) el.placeholder = `${T.state}...`;
      else if (T.holders.has(el)) { el.placeholder = T.holders.get(el); T.holders.delete(el); }
    }
  }
  // Every frame while it runs: each bar follows the loudness, with a slow wave
  // of its own so it stays alive while the model thinks.
  function talkBars(level) {
    T.level = T.level * 0.6 + level * 0.4;
    const t = performance.now() / 260;
    document.querySelectorAll("[data-talk].on path").forEach((p, n) => {
      const i = n % BAR_MAX.length;
      const idle = 0.55 + 0.18 * Math.sin(t + i * 1.1);
      const live = T.level * (0.75 + 0.25 * Math.sin(t * 2.3 + i * 2));
      p.style.transform = `scaleY(${Math.min(BAR_MAX[i], idle + live * BAR_MAX[i]).toFixed(3)})`;
    });
  }
  function talkEnd() {
    T.session?.stop();
    T.session = null;
    T.state = "";
    talkPaint();
  }
  // A request the voice hands to the agent: sent as if typed, and answered
  // with the agent's words once its turn ends.
  async function askAgent(text) {
    text = text.trim();
    if (!text) return "The request was empty.";
    const busy = agentCurrent();
    if (busy && busy.st.busy) return "The agent is still busy with the last request.";
    await agentSend(text);
    const s = agentCurrent();
    if (!s) return "The agent did not start.";
    while (s.st.busy && T.state) await new Promise((r) => setTimeout(r, 300));
    const items = s.st.items;
    let from = items.length;
    while (from > 0 && items[from - 1].type !== "user") from--;
    const words = items.slice(from).filter((i) => i.type === "text" || (i.type === "note" && i.level === "err")).map((i) => i.text).join("\n").trim();
    return (words || "The agent finished without saying anything.").slice(0, 6000);
  }
  // The agent session's talk so far, for the voice to go on from it.
  function agentTalk() {
    const s = agentCurrent();
    return (s ? s.st.items : [])
      .filter((i) => i.type === "user" || i.type === "text")
      .map((i) => ({ role: i.type === "user" ? "user" : "assistant", content: i.text }));
  }
  async function talkStart() {
    if (T.session || T.state) return talkEnd();
    const inChat = S.view === "chat";
    const inAgent = S.view === "agent";
    const heard = new Map();
    const said = new Map();
    let at = -1;
    const state = (t) => { T.state = t; talkPaint(); };
    state("Connecting");
    const session = await window.Realtime.start({
      invoke: (c, a) => core.invoke(c, a),
      instructions: inAgent
        ? window.Realtime.context(agentTalk(), 6000, window.Realtime.AGENT_VOICE)
        : window.Realtime.context(inChat ? S.msgs : []),
      tools: inAgent ? [window.Realtime.ASK_AGENT] : [],
      call: (name, args) => (name === "ask_agent" ? askAgent(String(args.request || "")) : "There is no such function."),
      on: (ev) => {
        if (ev.kind === "level") talkBars(Math.max(ev.you, ev.them));
        else if (ev.kind === "state") { if (T.state) state(ev.text); }
        else if (ev.kind === "turn") at = S.msgs.length;
        else if (inChat && (ev.kind === "you" || ev.kind === "reply")) {
          const map = ev.kind === "you" ? heard : said;
          let m = map.get(ev.id);
          if (!m) {
            if (!ev.text) return;
            m = { role: ev.kind === "you" ? "user" : "assistant", content: "" };
            map.set(ev.id, m);
            // The words of a turn can come after the answer to it has begun.
            if (ev.kind === "you" && at >= 0 && at < S.msgs.length) S.msgs.splice(at, 0, m);
            else S.msgs.push(m);
            if (ev.kind === "you") at = -1;
          }
          m.content = ev.text;
          renderLog();
          scrollEnd();
          if (ev.done) persist();
        } else if (ev.kind === "error") toast(ev.message);
        else if (ev.kind === "closed") { T.session = null; T.state = ""; talkPaint(); if (inChat) persist(); }
      },
    });
    // Ended with a tap while it was still connecting: the call that came up goes too.
    if (session && T.state) T.session = session;
    else session?.stop();
  }
  document.querySelectorAll("[data-talk]").forEach((b) => b.addEventListener("click", talkStart));
  talkReady();

  // Dictation: one phrase into the input, heard by Tachy's ears (`phone_dictate`).
  const agentMic = $("#agent-mic");
  let dictating = false;
  agentMic.addEventListener("click", async () => {
    if (dictating) { core.invoke("phone_dictate", { action: "stop" }).catch(() => {}); return; }
    dictating = true;
    agentMic.classList.add("on");
    agentMic.setAttribute("aria-pressed", "true");
    try {
      const r = await core.invoke("phone_dictate", { action: "start" });
      const t = ((r && r.text) || "").trim();
      if (t) {
        const v = agentInput.value;
        agentInput.value = v && !/\s$/.test(v) ? `${v} ${t}` : v + t;
        agentGrow();
      }
    } catch (err) { toast(errText(err)); }
    dictating = false;
    agentMic.classList.remove("on");
    agentMic.setAttribute("aria-pressed", "false");
  });
  function agentGrow() { agentInput.style.height = "auto"; agentInput.style.height = `${Math.min(agentInput.scrollHeight, window.innerHeight * 0.4)}px`; }
  agentInput.addEventListener("input", agentGrow);
  $("#agent-title").addEventListener("click", () => {
    $("#agent-mcp").value = S.prefs.agentMcp || "";
    paintSheet();
    sheet.showModal();
  });
  $("#agent-new").addEventListener("click", () => { A.active = ""; agentPaint(); agentInput.focus(); });
  $("#agent-sessions").addEventListener("click", (e) => {
    const b = e.target.closest("[data-sid]");
    if (!b) return;
    A.active = b.dataset.sid;
    sheet.close();
    agentPaint();
  });
  $("#agent-sheet-opts").addEventListener("change", (e) => {
    const s = agentCurrent();
    const opt = e.target.dataset && e.target.dataset.opt;
    if (s && opt) setOption(s, opt, e.target.value);
  });
  $("#agent-mcp").addEventListener("input", () => { S.prefs.agentMcp = $("#agent-mcp").value.trim(); savePrefs(); });
  // The session's choices open over the composer; with none, the sheet.
  $("#agent-model").addEventListener("click", () => {
    if (choices(agentCurrent()).length) {
      quick.hidden = !quick.hidden;
      paintQuick();
      return;
    }
    $("#agent-mcp").value = S.prefs.agentMcp || "";
    paintSheet();
    sheet.showModal();
  });
  $("#agent-end").addEventListener("click", async () => {
    const s = agentCurrent();
    if (!s || s.key == null) return;
    if (!s.st.ended && s.st.busy && !confirm(`${s.name} is still working. End it?`)) return;
    api.agent("POST", "/agent/close", { key: s.key }).catch(() => {});
    if (s.st.ended) {
      s.gone = true;
      A.list = A.list.filter((x) => x !== s);
      A.active = A.list.length ? A.list[0].id : "";
    }
    sheet.close();
    agentPaint();
  });
  agentLog.addEventListener("click", (e) => {
    const b = e.target.closest("[data-say]");
    if (b) agentSend(b.dataset.say);
    const t = e.target.closest("[data-tachy]");
    if (t && t.dataset.tachy === "setup") show("setup");
    else if (t) core.invoke("phone_pet", { action: t.dataset.tachy }).catch((err) => toast(errText(err)));
  });
  /* Tachy, the bubble over other apps, is an accessibility service of the
     Android app; the card says whether it is on. Elsewhere there is no card. */
  async function tachyState() {
    if (S.mode !== "local") return;
    let on = null;
    try { on = !!(await core.invoke("phone_pet", { action: "state" })).on; } catch { on = null; }
    if (on !== A.tachy) { A.tachy = on; if (!agentCurrent()) agentPaint(); }
  }
  agentLog.addEventListener("click", (e) => {
    const b = e.target.closest("[data-act='acp-answer']");
    const s = agentCurrent();
    if (!b || !s) return;
    const id = JSON.parse(b.dataset.ask);
    AC.apply(s.st, { kind: "answered", id });
    agentPaint();
    api.agent("POST", "/agent/answer", { key: s.key, id, option: b.dataset.opt }).catch((err) => toast(errText(err)));
  });
  // A tool the user folded or opened stays so. A click, not the toggle
  // event: repaints toggle too.
  agentLog.addEventListener("click", (e) => {
    const sum = e.target.closest("summary");
    const d = sum && sum.parentElement;
    const k = d && d.dataset.key;
    const s = agentCurrent();
    if (k && k.startsWith("td-") && s && s.st.tools[k.slice(3)]) s.st.tools[k.slice(3)].open = !d.open;
  }, true);
  // Only on a change: a repaint replaces the buttons a tap may be on.
  setInterval(() => { if (S.view === "agent" && !document.hidden && Date.now() - A.synced > 4000) agentSync().then((changed) => { if (changed) agentPaint(); }); }, 2000);

  /* ---- this phone ---- */

  const L = { state: null, remote: null };
  const gb = (b) => (b / 1e9).toFixed(1);
  const share = (have, bytes) => `${Math.floor((have / bytes) * 100)}% of ${gb(bytes)} GB`;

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
    if (st.runtime === "cloud") return "the cloud";
    if (st.runtime === "tachyon") return "CPU, tachyon runtime";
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
    paintLocal();
    return L.state;
  }

  function paintLocal() {
    paintLocalCard();
    if (S.view === "models") paintModels();
    if (S.view === "setup") paintSetup();
  }

  function paintLocalCard() {
    const st = L.state;
    const card = $("#local-card");
    card.hidden = !st || !st.built;
    if (card.hidden) return;
    const where = st.runtime === "tachyon" ? "CPU with tachyon's own runtime"
      : `${st.devices.some((d) => d.kind === "npu") ? "NPU, GPU" : "GPU"} or CPU`;
    $("#local-hint").textContent = st.problem
      || (st.runtime === "cloud"
        ? `${st.model} answers in the cloud with your key: the chat's messages go to its provider. Models has the phone's own.`
        : `${st.model} answers on the phone's ${where}, without a computer and, once downloaded, without a network. It takes ${gb(st.bytes)} GB; Models has others.`);
    const downloading = st.download === st.active;
    const partial = st.runtime !== "cloud" && st.have > 0 && !st.ready;
    $("#local-progress").hidden = !(downloading || partial);
    $("#local-bar").style.width = `${Math.min(100, (st.have / st.bytes) * 100).toFixed(1)}%`;
    $("#local-note").textContent = st.runtime === "cloud" ? "In the cloud" : st.ready ? "Downloaded"
      : downloading ? share(st.have, st.bytes)
      : partial ? `Paused at ${share(st.have, st.bytes)}`
      : st.download ? "Another model is downloading" : "";
    const go = $("#local-go");
    go.disabled = !!st.problem || (!!st.download && !downloading && !st.ready);
    go.textContent = st.ready ? "Start" : downloading ? "Pause" : partial ? "Resume" : "Download";
  }

  $("#local-go").addEventListener("click", async () => {
    const st = L.state;
    if (!st) return;
    if (st.ready) { enterLocal(); return; }
    if (st.download === st.active) { await core.invoke("phone_local_cancel").catch(() => {}); return; }
    localError("");
    const err = await download(st.active);
    if (err) localError(err);
  });
  $("#local-models").addEventListener("click", () => show("models"));

  /* Setup: what the app may do on this phone, each with the way to its
     switch. The state comes from the Android app; elsewhere there is none. */
  const SU = { state: null, asked: {} };
  const CHECK = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5 12.5l4.5 4.5L19 7.5"/></svg>';

  async function setupRefresh() {
    try { SU.state = await core.invoke("phone_setup", { action: "state" }); } catch { SU.state = null; }
    paintSetup();
  }

  function setupItems() {
    const st = SU.state || {};
    const m = L.state || {};
    const asked = (k) => SU.asked[k] ? "Open settings" : "Allow";
    return [
      { id: "model", title: "A model on this phone", ok: !!m.ready,
        text: m.ready ? `${m.model} is downloaded.` : "The agent, chats and Tachy answer with a model on the phone: download one first.",
        act: "Models", go: () => show("models") },
      { id: "notifications", title: "Notifications", ok: !!st.notifications,
        text: "An answer's progress while the app is in the background; the notification also keeps the answer running there.",
        act: asked("notifications"), go: () => setupAsk("notifications") },
      { id: "background", title: "Run in the background", ok: !!st.background,
        text: "Otherwise the phone may stop the app soon after you leave it, and Tachy goes quiet. Android asks whether the app may ignore battery optimization.",
        act: "Allow", go: () => setupOpen("background") },
      { id: "tachy", title: "Tachy over other apps", ok: !!st.tachy,
        text: st.tachy
          ? (st.tachyRunning ? "On: Tachy floats over your apps." : "On; Tachy appears in a moment.")
          : "An Accessibility switch gives Tachy its bubble over other apps, the text of the screen and taps. The button opens Tachy's switch.",
        act: "Open Tachy's switch", go: () => setupOpen("tachy"),
        help: !st.tachy && st.sdk >= 33
          ? "Switch greyed out, or Android says the setting is unavailable? Try the switch once, then in App info open the menu at the top right, tap Allow restricted settings, and come back to the switch."
          : "",
        helpAct: "App info", helpGo: () => setupOpen("app") },
      { id: "microphone", title: "Microphone", optional: true, ok: !!st.microphone,
        text: "To talk to Tachy: hold the bubble, or tap the mic in its panel. The phone's speech recognizer hears for it, on the phone when it has the language, otherwise through the phone's speech service.",
        act: asked("microphone"), go: () => setupAsk("microphone") },
      { id: "location", title: "Location", optional: true, ok: !!st.location,
        text: "For \"where am I\" and answers about places nearby. Android would also ask the first time the agent needs it.",
        act: asked("location"), go: () => setupAsk("location") },
    ];
  }

  function paintSetup() {
    if (S.view !== "setup") return;
    const items = setupItems();
    const android = !!SU.state;
    const need = items.filter((i) => !i.optional);
    $("#setup-count").textContent = android
      ? `${need.filter((i) => i.ok).length} of ${need.length} ready${items.some((i) => i.optional && !i.ok) ? ", location is up to you" : ""}`
      : "Setup works in the Android app.";
    $("#setup-list").innerHTML = items.map((i) => `<div class="setup-item${i.ok ? " ok" : ""}">
        <span class="setup-mark">${i.ok ? CHECK : ""}</span>
        <div class="setup-body">
          <b>${esc(i.title)}${i.optional ? ' <span class="faint small">optional</span>' : ""}</b>
          <p class="muted small">${esc(i.text)}</p>
          ${i.ok || (!android && i.id !== "model") ? "" : `<button type="button" class="btn${i.optional ? "" : " primary"}" data-setup="${i.id}">${esc(i.act)}</button>`}
          ${i.help ? `<p class="faint small">${esc(i.help)} <button type="button" class="link" data-setup-help="${i.id}">${esc(i.helpAct)}</button></p>` : ""}
        </div>
      </div>`).join("");
  }

  async function setupAsk(what) {
    if (SU.asked[what]) { setupOpen(what); return; }
    SU.asked[what] = true;
    try { SU.state = await core.invoke("phone_setup", { action: "ask", what }); } catch (err) { toast(errText(err)); }
    paintSetup();
  }

  function setupOpen(what) {
    core.invoke("phone_setup", { action: "open", what }).catch((err) => toast(errText(err)));
  }

  $("#setup-list").addEventListener("click", (e) => {
    const b = e.target.closest("[data-setup], [data-setup-help]");
    if (!b) return;
    const item = setupItems().find((i) => i.id === (b.dataset.setup || b.dataset.setupHelp));
    if (item) (b.dataset.setup ? item.go : item.helpGo)();
  });
  $("#setup-done").addEventListener("click", () => {
    S.prefs.setupSeen = true;
    savePrefs();
    show(S.mode === "local" && api.agent ? "agent" : S.link ? "chat" : "connect");
  });
  $("#menu-setup").addEventListener("click", () => { $("#menu").close(); show("setup"); });
  $("#models-back").addEventListener("click", () => show("connect"));
  $("#local-backend").addEventListener("change", async () => {
    try { await core.invoke("phone_local_backend", { backend: $("#local-backend").value }); } catch (e) { modelsError(errText(e)); }
    await localRefresh();
  });
  $("#local-context").addEventListener("change", async () => {
    try { await core.invoke("phone_local_context", { context: Number($("#local-context").value) }); } catch (e) { modelsError(errText(e)); }
    await localRefresh();
  });

  /* ---- models on this phone ---- */

  const M = { armed: "", errors: {}, results: null, open: "", files: {} };
  const FIT = { fits: ["ok", "Fits"], tight: ["warn", "Tight fit"], too_big: ["err", "Too big for this phone"], streams: ["warn", "Larger than memory: runs slowly from storage"] };
  const tag = (text, kind) => `<span class="tag ${kind || ""}">${esc(text)}</span>`;
  const baseName = (p) => p.split("/").pop();

  function modelsError(text) {
    const e = $("#models-error");
    e.textContent = text || "";
    e.hidden = !text;
  }

  /* Downloads model `id`; resolves with an error text, or "" when it
     finished or was paused. */
  async function download(id) {
    M.errors[id] = "";
    const ch = new core.Channel();
    ch.onmessage = (p) => {
      const st = L.state;
      if (!st) return;
      st.download = p.id;
      const m = st.models.find((x) => x.id === p.id);
      if (m) m.have = p.have;
      if (p.id === st.active) st.have = p.have;
      paintLocal();
    };
    if (L.state) { L.state.download = id; paintLocal(); }
    let err = "";
    try { await core.invoke("phone_local_download", { id, onEvent: ch }); } catch (e) {
      const t = errText(e);
      if (!/paused/i.test(t)) err = t;
    }
    M.errors[id] = err;
    await localRefresh();
    return err;
  }

  function modelRow(m) {
    const st = L.state;
    const active = m.id === st.active;
    const loading = st.download === m.id;
    const partial = m.have > 0 && !m.ready;
    const fit = FIT[m.fit];
    const tags = [
      m.runtime === "tachyon" ? tag("tachyon", "accent") : "",
      m.quant ? tag(m.quant, m.quant === "Q4_0" ? "ok" : "") : "",
      tag(`${gb(m.bytes)} GB`),
      fit && !m.ready ? tag(fit[1], fit[0]) : "",
      active ? tag("Active", "accent") : "",
    ].join("");
    const meta = [m.repo, m.params ? `${(m.params / 1e9).toFixed(1)}B parameters` : "", m.architecture, m.license ? `license: ${m.license}` : ""].filter(Boolean).join(" - ");
    const act = (label, what, primary, disabled) => `<button type="button" class="btn small${primary ? " primary" : ""}" data-act="${what}"${disabled ? " disabled" : ""}>${label}</button>`;
    let main;
    if (loading) main = act("Pause", "pause");
    else if (m.ready) main = active ? act("Active", "", false, true) : act("Use", "use", true, !!st.problem);
    else main = act(partial ? "Resume" : "Download", "download", true, !!st.problem || !!st.download);
    const removable = !loading && (m.ready || partial || !m.builtin);
    const del = removable ? act(M.armed === m.id ? "Tap again" : m.builtin ? "Delete" : "Remove", "delete", false) : "";
    const note = m.ready ? "On the phone"
      : loading ? share(m.have, m.bytes)
      : partial ? `Paused at ${share(m.have, m.bytes)}` : "";
    const bar = loading || partial ? `<div class="progress"><span style="width:${Math.min(100, (m.have / m.bytes) * 100).toFixed(1)}%"></span></div>` : "";
    const err = M.errors[m.id] ? `<div class="error">${esc(M.errors[m.id])}</div>` : "";
    return `<div class="model${active ? " on" : ""}" data-id="${esc(m.id)}">
      <div class="row"><b>${esc(m.name)}</b><span class="spacer"></span><span class="tags">${tags}</span></div>
      <small>${esc(meta)}</small>${bar}${err}
      <div class="row"><span class="faint small">${esc(note)}</span><span class="spacer"></span>${del}${main}</div>
    </div>`;
  }

  function paintModels() {
    const st = L.state;
    if (!st) return;
    $("#ph-memory").textContent = st.memory ? `${gb(st.memory)} GB` : "-";
    $("#ph-storage").textContent = st.storage_free != null ? `${gb(st.storage_free)} GB` : "-";
    const sel = $("#local-backend");
    const opts = ["auto", ...st.devices.map((d) => d.name)];
    sel.innerHTML = opts.map((v) => `<option value="${esc(v)}">${esc(deviceLabel(v))}</option>`).join("");
    sel.value = opts.includes(st.backend) ? st.backend : "auto";
    // The device choice is llama.cpp's; tachyon's runtime runs on the CPU.
    $("#local-backend-row").hidden = !!st.problem || st.devices.length < 2 || st.runtime === "tachyon";
    const ctx = $("#local-context");
    const sizes = st.contexts || [];
    ctx.innerHTML = sizes.map((n) => `<option value="${n}">${n / 1024}K tokens</option>`).join("");
    ctx.value = String(st.context);
    $("#local-context-row").hidden = $("#local-context-hint").hidden = !!st.problem || !sizes.length;
    $("#models-hint").textContent = st.problem
      || "Chats on this phone run on the active model. The fit is an estimate against the phone's memory; a model that does not fit makes Android close other apps, or this one.";
    $("#models-list").innerHTML = st.models.map(modelRow).join("") + (st.cloud || []).map(cloudRow).join("");
    if (!M.cloud && native && window.CloudUI) {
      M.cloud = window.CloudUI.mount($("#cloud-panel"), {
        invoke: (cmd, args) => core.invoke(cmd, args),
        say: (text, bad) => (bad ? modelsError(text) : toast(text)),
        changed: () => { localRefresh(); talkReady(); },
      });
    }
  }

  // A cloud model picked under Cloud models (`src/cloud.rs`): chats use it like the phone's.
  function cloudRow(m) {
    const active = m.id === L.state.active;
    return `<div class="model${active ? " on" : ""}" data-id="${esc(m.id)}">
      <div class="row"><b>${esc(m.name)}</b><span class="spacer"></span><span class="tags">${tag("cloud")}${active ? tag("Active", "accent") : ""}</span></div>
      <div class="row"><span class="faint small">With your key; the chat goes to the provider</span><span class="spacer"></span>
        <button type="button" class="btn small${active ? "" : " primary"}" data-act="use"${active ? " disabled" : ""}>${active ? "Active" : "Use"}</button></div>
    </div>`;
  }

  $("#models-list").addEventListener("click", async (e) => {
    const b = e.target.closest("button[data-act]");
    const row = e.target.closest(".model");
    if (!b || !row || b.disabled) return;
    const id = row.dataset.id;
    const act = b.dataset.act;
    modelsError("");
    if (act !== "delete") M.armed = "";
    if (act === "download") { await download(id); return; }
    if (act === "pause") { await core.invoke("phone_local_cancel").catch(() => {}); return; }
    if (act === "use") {
      try { await core.invoke("phone_local_use", { id }); } catch (err) { modelsError(errText(err)); return; }
      await localRefresh();
      if (S.mode === "local" && L.state) {
        S.model = L.state.model;
        if (!S.msgs.length) renderLog();
      }
      toast(`Chats run on ${L.state ? L.state.model : "the new model"}`);
      return;
    }
    if (act === "delete") {
      if (M.armed !== id) { M.armed = id; paintModels(); return; }
      M.armed = "";
      try { await core.invoke("phone_local_delete", { id }); } catch (err) { modelsError(errText(err)); }
      delete M.errors[id];
      await localRefresh();
      paintHub();
    }
  });

  /* Tachy's voices (src/voice.rs): a list like the models', by kind. */
  const V = { state: null, dl: null, armed: "", error: "", playing: "" };
  async function voicesRefresh() {
    try { V.state = await core.invoke("voice_state"); } catch { V.state = null; }
    paintVoices();
  }
  function voiceRow(v) {
    const mb = (b) => `${Math.round(b / 1e6)} MB`;
    const dl = V.dl && V.dl.id === v.id ? V.dl : null;
    const partial = v.have > 0 && !v.present;
    const act = (label, what, primary, disabled) => `<button type="button" class="btn small${primary ? " primary" : ""}" data-act="${what}"${disabled ? " disabled" : ""}>${label}</button>`;
    let main;
    if (dl || v.downloading) main = act("Pause", "pause");
    else if (v.present) main = v.chosen ? act("In use", "", false, true) : act("Use", "use", true);
    else main = act(partial ? "Resume" : "Download", "download", true, !!V.dl);
    const del = !dl && (v.present || partial) ? act(V.armed === v.id ? "Tap again" : "Delete", "delete", false) : "";
    const listen = v.sample ? act(V.playing === v.id ? "Stop" : "Listen", "listen", false) : "";
    const have = dl ? dl.have : v.have;
    const bar = dl || partial ? `<div class="progress"><span style="width:${Math.min(100, (have / v.bytes) * 100).toFixed(1)}%"></span></div>` : "";
    const part = `${Math.floor((have / v.bytes) * 100)}% of ${mb(v.bytes)}`;
    const note = v.present ? "On the phone" : dl ? part : partial ? `Paused at ${part}` : "";
    return `<div class="model${v.chosen ? " on" : ""}" data-id="${esc(v.id)}" data-kind="${esc(v.kind)}">
      <div class="row"><b>${esc(v.name)}</b><span class="spacer"></span><span class="tags">${tag(v.kind === "listen" ? "Listens" : "Speaks", "accent")}${tag(mb(v.bytes))}${v.chosen ? tag("In use", "ok") : ""}</span></div>
      <small>${esc(v.langs)} - ${esc(v.about)} - license: ${esc(v.license)}</small>${bar}
      <div class="row"><span class="faint small">${esc(note)}</span><span class="spacer"></span>${listen}${del}${main}</div>
    </div>`;
  }
  function paintVoices() {
    const box = $("#voices-list");
    if (!box) return;
    const err = $("#voices-error");
    err.textContent = V.error;
    err.hidden = !V.error;
    if (!V.state) { box.innerHTML = ""; return; }
    const speaks = V.state.voices.some((v) => v.kind === "speak" && v.chosen);
    box.innerHTML = V.state.voices.map(voiceRow).join("")
      + (speaks ? `<div class="row"><span class="faint small">Reading answers with a downloaded voice.</span><span class="spacer"></span><button type="button" class="btn small" data-act="system">Use the phone's voice</button></div>` : "");
  }
  // A voice's sound (`voice_sample`): its recording, or a phrase it reads.
  let sampleAudio = null;
  async function playSample(id) {
    const was = V.playing;
    if (sampleAudio) { sampleAudio.pause(); URL.revokeObjectURL(sampleAudio.src); sampleAudio = null; }
    V.playing = "";
    if (was === id) return;
    V.playing = id;
    paintVoices();
    const bytes = new Uint8Array(await core.invoke("voice_sample", { id }));
    const a = new Audio(URL.createObjectURL(new Blob([bytes], { type: bytes[0] === 0x52 ? "audio/wav" : "audio/mpeg" })));
    sampleAudio = a;
    a.onended = () => { if (sampleAudio === a) { URL.revokeObjectURL(a.src); sampleAudio = null; V.playing = ""; paintVoices(); } };
    await a.play();
  }
  $("#voices-list").addEventListener("click", async (e) => {
    const b = e.target.closest("button[data-act]");
    if (!b || b.disabled) return;
    const row = e.target.closest(".model");
    const id = row && row.dataset.id;
    const act = b.dataset.act;
    V.error = "";
    if (act !== "delete") V.armed = "";
    try {
      if (act === "download") {
        const ch = new core.Channel();
        V.dl = { id, have: 0 };
        let last = 0;
        ch.onmessage = (p) => {
          V.dl = { id, have: p.have };
          if (Date.now() - last > 300) { last = Date.now(); paintVoices(); }
        };
        paintVoices();
        try { await core.invoke("voice_download", { id, onEvent: ch }); }
        catch (err) { const t = errText(err); if (!/paused/i.test(t)) V.error = t; }
        V.dl = null;
      } else if (act === "listen") {
        try { await playSample(id); } catch (err) { V.playing = ""; V.error = errText(err); }
        paintVoices();
        return;
      } else if (act === "pause") await core.invoke("voice_cancel");
      else if (act === "use") await core.invoke("voice_use", { kind: row.dataset.kind, id });
      else if (act === "system") await core.invoke("voice_use", { kind: "speak", id: null });
      else if (act === "delete") {
        if (V.armed !== id) { V.armed = id; paintVoices(); return; }
        V.armed = "";
        await core.invoke("voice_delete", { id });
      }
    } catch (err) { V.error = errText(err); }
    await voicesRefresh();
  });

  function fileRow(r, f) {
    const id = `${r.repo}/${f.path}`;
    const listed = L.state && L.state.models.some((m) => m.id === id);
    const fit = FIT[f.fit];
    return `<div class="stack">
      <div class="row"><b class="mono">${esc(f.quant || "GGUF")}</b>${f.quant === "Q4_0" ? tag("Fastest here", "ok") : ""}${tag(`${gb(f.bytes)} GB`)}${fit ? tag(fit[1], fit[0]) : ""}<span class="spacer"></span>${listed
        ? `<button type="button" class="btn small" disabled>In the list</button>`
        : `<button type="button" class="btn small primary" data-act="add" data-repo="${esc(r.repo)}" data-path="${esc(f.path)}">Download</button>`}</div>
      <small class="faint">${esc(f.path)}</small>
    </div>`;
  }

  function paintHub() {
    const box = $("#hub-results");
    if (!M.results) { box.innerHTML = ""; return; }
    box.innerHTML = M.results.map((r) => {
      const open = M.open === r.id;
      const f = M.files[r.id];
      let inner = "";
      if (open) {
        if (!f) inner = `<div class="muted small">Listing files...</div>`;
        else if (f.error) inner = `<div class="error">${esc(f.error)}</div>`;
        else {
          const meta = [f.architecture, f.params ? `${(f.params / 1e9).toFixed(1)}B parameters` : "", f.license ? `license: ${f.license}` : ""].filter(Boolean).join(" - ");
          inner = (meta ? `<small class="faint">${esc(meta)}</small>` : "")
            + (f.files.map((x) => fileRow(f, x)).join("") || `<div class="muted small">No GGUF file here that the phone can run.</div>`);
        }
      }
      return `<div class="stack">
        <button type="button" class="item" data-repo="${esc(r.id)}"><span><b>${esc(r.id)}</b><small>${r.downloads != null ? `${Number(r.downloads).toLocaleString()} downloads` : "Repo"}</small></span></button>
        ${open ? `<div class="files">${inner}</div>` : ""}
      </div>`;
    }).join("") || `<div class="muted small">Nothing found.</div>`;
  }

  async function openRepo(repo) {
    M.open = M.open === repo ? "" : repo;
    paintHub();
    if (!M.open || (M.files[repo] && !M.files[repo].error)) return;
    delete M.files[repo];
    try { M.files[repo] = await core.invoke("phone_hub_files", { repo }); } catch (e) { M.files[repo] = { error: errText(e) }; }
    paintHub();
  }

  $("#hub-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const q = $("#hub-q").value.trim();
    if (!q) return;
    $("#hub-q").blur();
    const box = $("#hub-results");
    box.innerHTML = `<div class="muted small">Searching...</div>`;
    let found;
    try { found = await core.invoke("phone_hub_search", { query: q }); } catch (err) {
      box.innerHTML = `<div class="error">${esc(errText(err))}</div>`;
      return;
    }
    if (/^[\w.-]+\/[\w.-]+$/.test(q) && !found.some((f) => f.id === q)) found.unshift({ id: q, downloads: null });
    M.results = found;
    M.open = "";
    M.files = {};
    paintHub();
    if (found.length === 1) openRepo(found[0].id);
  });

  $("#hub-results").addEventListener("click", async (e) => {
    const add = e.target.closest("[data-act='add']");
    if (add) {
      if (add.disabled) return;
      add.disabled = true;
      add.textContent = "Adding...";
      let id;
      try { id = await core.invoke("phone_local_add", { repo: add.dataset.repo, path: add.dataset.path }); } catch (err) {
        add.disabled = false;
        add.textContent = "Download";
        toast(errText(err));
        return;
      }
      await localRefresh();
      paintHub();
      $("#models-list").scrollIntoView({ behavior: "smooth", block: "start" });
      if (L.state && L.state.download) { toast("Added. Download it when the other model is done."); return; }
      download(id);
      return;
    }
    const item = e.target.closest(".item[data-repo]");
    if (item) openRepo(item.dataset.repo);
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
    // The first start on the phone's model goes through setup once.
    if (S.mode === "local" && !S.prefs.setupSeen) show("setup");
    else show(api.agent && (S.mode === "local" || S.prefs.view === "agent") ? "agent" : "chat");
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
    if (!S.link) {
      openConnect();
      // The app's first start: setup before anything else.
      if (native && !S.prefs.setupSeen) show("setup");
      return;
    }
    if (!native) {
      try { await api.connect({ token: store.get(TOKEN) }); } catch (e) {
        if (/refused/.test(errText(e))) { await api.forget(); S.link = null; openConnect(errText(e)); return; }
      }
    }
    enter();
  }

  start();
})();
