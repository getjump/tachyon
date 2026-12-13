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
  /* The Android app pads its WebView by the system bars and the keyboard
     (MainActivity), so the page drops its own env() insets there. */
  if (native) document.documentElement.classList.add("native-insets");
  const errText = (e) => (typeof e === "string" ? e : (e && e.message) || String(e));
  // Dictation and talk (ui/voice.js): the app has them through its Rust side, a browser through its own recognizer.
  window.Voice.init({ surface: "phone", toast: (message) => toast(message, { kind: "error" }) });

  const store = {
    get(k) { try { return localStorage.getItem(k); } catch { return null; } },
    set(k, v) { try { localStorage.setItem(k, v); } catch { /* storage may be off */ } },
    del(k) { try { localStorage.removeItem(k); } catch { /* storage may be off */ } },
  };
  const TOKEN = "tachyon.token";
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

  const views = { connect: $("#view-connect"), chat: $("#view-chat"), agent: $("#view-agent"), models: $("#view-models"), status: $("#view-status"), setup: $("#view-setup"), settings: $("#view-settings") };
  /* The lowest bar over the page: the composer of a chat view or the tab
     bar. toast.js asks where it ends, so a notice sits just above it instead
     of covering the Send button. */
  function toastBottom() {
    let top = window.innerHeight;
    const view = views[S.view];
    const bars = [$("#tabs"), ...(view && view.classList.contains("chat") ? view.querySelectorAll("form") : [])];
    for (const el of bars) {
      if (!el || el.hidden || !el.offsetParent) continue;
      const r = el.getBoundingClientRect();
      if (r.height && r.top < top) top = r.top;
    }
    return Math.round(window.innerHeight - top) + 8;
  }
  toast.anchor = toastBottom;

  function setChip(kind, text) {
    const chip = $("#chip");
    chip.hidden = !S.link;
    chip.className = `chip ${kind}`;
    $("#chip-text").textContent = text;
  }

  /* Why a tab is greyed out, for the tap that finds it so. */
  const TAB_WHY = {
    chat: "On this phone the agent is the chat.",
    agent: "This server has no coding agent.",
    models: native ? "Models run on this phone. Open the menu and choose Run on this phone." : "Models are managed in the Tachyon app on the phone.",
  };
  /* The four slots never leave: a tab that does not apply greys out, so the bar does not reflow when the mode changes. */
  function tabAvailable(view) {
    if (view === "chat") return !(S.mode === "local" && api.agent);
    if (view === "agent") return !!api.agent;
    if (view === "models") return S.mode === "local";
    return true;
  }
  function paintTabs() {
    document.querySelectorAll(".tab").forEach((t) => {
      const ok = tabAvailable(t.dataset.view);
      t.classList.toggle("off", !ok);
      t.setAttribute("aria-disabled", String(!ok));
    });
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
    paintTabs();
    if (S.mode !== "local" && (view === "chat" || view === "agent")) { S.prefs.view = view; savePrefs(); }
    document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("on", t.dataset.view === view));
    if (view === "chat") { scrollEnd(true); }
    if (view === "models") { paintModels(); localRefresh(); }
    if (view === "settings") { mountCloud(); voicesRefresh(); }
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
      ? "On the Mac, turn on Share on the network in Tachyon's Settings. Scan its QR code, or copy the address and the token."
      : `This page is served by ${location.host}. Scan the QR code shown by Tachyon on the Mac, or paste the token.`;
    $("#addr-row").hidden = !native;
    $("#scan").hidden = !native;
    $("#found-box").hidden = !native;
    $("#token").value = "";
    showError(message);
    show("connect");
    // The card is reserved from the first frame, so what loads after it does not push the form.
    $("#local-card").hidden = !native;
    $("#local-card").classList.toggle("loading", native && !L.state);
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

  /* ---- chat ----
     Several chats, kept on the phone when "Keep chats" is on (tachyon.chats)
     and in memory otherwise. S.msgs is the open chat's messages. */

  const CHATS = "tachyon.chats";
  const { messageByKey, paintMessages, follow, delta } = window.chatCore;
  const log = $("#log");
  const pin = follow(log);
  const EXAMPLES = ["Explain how attention works in a transformer", "Write a Python function that merges two sorted lists", "What are the trade-offs of running a model locally?", "Help me draft a short, polite follow-up email"];
  const EFFORTS = [["", "Server default"], ["none", "Off"], ["low", "Low"], ["medium", "Medium"], ["high", "High"]];

  const chatTitle = (msgs) => {
    const u = msgs.find((m) => m.role === "user");
    return u ? u.content.replace(/\s+/g, " ").slice(0, 48) : "New chat";
  };
  const freshChat = () => ({ id: Date.now(), title: "New chat", msgs: [] });
  let chats = []; // every chat that has a message, the open one first once it has
  let cur = freshChat();
  Object.defineProperty(S, "msgs", { get: () => cur.msgs, set: (v) => { cur.msgs = v; } });

  function chatsLoad() {
    if (S.prefs.keep) {
      try {
        const v = JSON.parse(store.get(CHATS) || "null");
        if (v && Array.isArray(v.chats)) {
          chats = v.chats.filter((c) => c && Array.isArray(c.msgs) && c.msgs.length);
          cur = chats.find((c) => c.id === v.active) || freshChat();
        }
      } catch { /* a damaged copy is as good as none */ }
      // The single chat an earlier version kept.
      const old = store.get("tachyon.chat");
      if (old && !chats.length) {
        try {
          const msgs = JSON.parse(old);
          if (Array.isArray(msgs) && msgs.length) { cur = { id: Date.now(), title: chatTitle(msgs), msgs }; chats = [cur]; }
        } catch { /* as above */ }
      }
    }
    store.del("tachyon.chat");
  }
  chatsLoad();

  function persist() {
    cur.title = chatTitle(cur.msgs);
    chats = chats.filter((c) => c !== cur);
    if (cur.msgs.length) chats.unshift(cur);
    if (S.prefs.keep) store.set(CHATS, JSON.stringify({ active: cur.id, chats: chats.slice(0, 30).map((c) => ({ id: c.id, title: c.title, msgs: c.msgs.slice(-60).filter((m) => !m.pending) })) }));
    else store.del(CHATS);
  }

  const chatC = (() => {
    document.getElementById("log").insertAdjacentHTML("afterend", window.Composer.html({ id: "chat", placeholder: "Message", enter: "newline", mic: true, talk: true }));
    return window.Composer.mount($("#chat-form"), {
      enter: "newline",
      maxHeight: () => window.innerHeight * 0.4,
      onSend: (text) => send(text),
      onStop: () => api.stop(S.chatId),
      onOpt: (id, v) => chatOpt(id, v),
      voice: { key: "chat", talk: () => chatTalk() },
    });
  })();

  function chatEmpty() {
    const where = S.mode === "local" ? "It runs on this phone, without a network." : `It runs on ${S.link ? S.link.name : "the Mac"}.`;
    return window.chatCore.emptyHtml({ hello: "What can I help with?", sub: S.model ? `Ask ${S.model} anything. ${where}` : "Ask anything.", say: EXAMPLES });
  }

  function renderLog() {
    paintChat();
    if (!S.msgs.length) {
      window.chatCore.morph(log, chatEmpty());
      return;
    }
    paintMessages(log, S.msgs, S.busy);
    pin.after();
  }
  const scrollEnd = (force) => (force ? pin.stick() : pin.after());

  // Streaming repaints once a frame, and only the message that changed.
  let frame = 0;
  function paintLast() {
    if (frame) return;
    frame = requestAnimationFrame(() => { frame = 0; renderLog(); });
  }

  function temperature() {
    const t = S.prefs.temperature === "" ? NaN : Number(S.prefs.temperature);
    return Number.isFinite(t) ? Math.min(2, Math.max(0, t)) : undefined;
  }
  function maxTokens() {
    const n = Math.floor(Number(S.prefs.maxTokens));
    return S.prefs.maxTokens !== "" && n > 0 ? n : undefined;
  }

  function setBusy(on) {
    S.busy = on;
    chatC.setBusy(on);
  }

  /* The settings of the chat: the composer's popover and the sheet behind
     the title show the same ones. */
  function chatGroups() {
    return [
      { id: "effort", name: "Thinking", value: S.prefs.effort, options: EFFORTS.map(([value, name]) => ({ value, name })) },
      { id: "temperature", type: "number", name: "Temperature", placeholder: "Default", step: 0.1, min: 0, max: 2, value: S.prefs.temperature },
      { id: "maxTokens", type: "number", name: "Max tokens", placeholder: "Default", step: 1, min: 1, value: S.prefs.maxTokens },
    ];
  }
  function chatOpt(id, v) {
    if (id === "keep") { S.prefs.keep = !!v; savePrefs(); persist(); return; }
    if (id === "delete") { chatDelete(); return; }
    S.prefs[id] = id === "effort" ? v : String(v).trim();
    savePrefs();
    paintChat();
  }
  function chatDelete() {
    if (S.busy) return;
    chats = chats.filter((c) => c !== cur);
    cur = freshChat();
    persist();
    chatSheet.close();
    paintChat();
    renderLog();
  }
  function paintChat() {
    $("#chat-title-text").textContent = cur.title;
    $("#chat-title-sub").textContent = S.mode === "local" ? "This phone" : S.link ? S.link.name : "";
    const level = (EFFORTS.find(([v]) => v === S.prefs.effort) || [])[1];
    chatC.setPill([S.model || "Model", S.prefs.effort && level].filter(Boolean).join(" · "), false);
    chatC.setPop(chatGroups());
    if (chatSheet.open) paintChatSheet();
  }

  const chatSheet = $("#chat-sheet");
  window.Composer.pop($("#chat-opts"), (id, v) => chatOpt(id, v), [], true);
  // The model's name is on the button and under the title: they follow it.
  let modelName = S.model;
  Object.defineProperty(S, "model", { get: () => modelName, set: (v) => { if (v !== modelName) { modelName = v; paintChat(); } } });
  function paintChatSheet() {
    const row = (id, title, sub) => `<button type="button" class="item session${(id === "" ? !cur.msgs.length : id === cur.id) ? " on" : ""}" data-cid="${esc(String(id))}"><span class="session-text"><b>${esc(title)}</b>${sub ? `<span class="faint">${esc(sub)}</span>` : ""}</span></button>`;
    $("#chat-list").innerHTML = row("", "New chat", "")
      + chats.map((c) => {
        const n = c.msgs.filter((m) => m.role === "user").length;
        return row(c.id, c.title, `${n} ${n === 1 ? "message" : "messages"}`);
      }).join("");
    window.Composer.fill($("#chat-opts"), [
      ...chatGroups(),
      { id: "keep", type: "check", text: "Keep chats on this phone", value: S.prefs.keep },
      ...(cur.msgs.length ? [{ id: "delete", type: "action", text: "Delete this chat", danger: true }] : []),
    ]);
  }
  $("#chat-title-btn").addEventListener("click", () => { paintChatSheet(); chatSheet.showModal(); });
  $("#chat-list").addEventListener("click", (e) => {
    const b = e.target.closest("[data-cid]");
    if (!b) return;
    chatSheet.close();
    chatOpen(b.dataset.cid ? Number(b.dataset.cid) : 0);
  });
  $("#chat-new").addEventListener("click", () => { chatOpen(0); chatC.focus(); });

  function chatOpen(id) {
    // The reply being written belongs to the chat it was asked in.
    if (S.busy) { toast("Stop the answer first"); return; }
    persist();
    cur = (id && chats.find((c) => c.id === id)) || freshChat();
    persist();
    paintChat();
    renderLog();
    pin.stick();
  }

  async function send(text) {
    // No text: the last answer again.
    if (text === null) { if (S.msgs[S.msgs.length - 1]?.role === "assistant") S.msgs.pop(); }
    else S.msgs.push({ role: "user", content: text });
    const bot = { role: "assistant", content: "", reasoning: "" };
    S.msgs.push(bot);
    const id = Date.now();
    S.chatId = id;
    setBusy(true);
    persist();
    paintChat();
    renderLog();
    scrollEnd(true);
    const wire = S.msgs.slice(0, -1).map((m) => ({ role: m.role, content: m.role === "user" ? m.content : splitThink(m.content).answer })).filter((m) => m.content);
    const req = { id, model: S.model || undefined, messages: wire, reasoning: S.prefs.effort || undefined, temperature: temperature(), max_tokens: maxTokens() };
    try {
      await api.chat(req, (e) => {
        if (e.kind === "delta") { delta(bot, e.content || "", e.reasoning || ""); paintLast(); }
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
    paintChat();
    renderLog();
    if (bot.error && /refused the token/i.test(bot.error)) tokenRefused();
  }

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
  const copied = (text) => copyText(text).then(() => toast("Copied.", { timeout: 1500 }), () => toast("Cannot copy here", { kind: "error" }));
  window.chatCore.wireFolds(log, messageByKey(() => S.msgs));
  log.addEventListener("click", (e) => {
    const say = e.target.closest("[data-say]");
    if (say) { if (!S.busy) send(say.dataset.say); return; }
    const b = e.target.closest("[data-act]");
    if (!b) return;
    if (b.dataset.act === "copy-code") copied(b.closest(".md-code").querySelector("pre").textContent);
    else if (b.dataset.act === "msg-copy") copied(splitThink(S.msgs[Number(b.dataset.i)].content).answer);
    else if (b.dataset.act === "msg-again" && !S.busy) send(null);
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
  const savePrefs = () => store.set(PREFS, JSON.stringify(S.prefs));
  $("#menu-btn").addEventListener("click", () => {
    const isLocal = S.mode === "local";
    $("#menu-setup").hidden = !isLocal;
    $("#menu-settings").hidden = !native;
    $("#menu-server-title").textContent = isLocal ? "This phone" : "Server";
    $("#menu-server").textContent = isLocal ? localWhere() : S.link ? linkLabel(S.link) : "";
    armed = false;
    $("#forget").textContent = "Disconnect";
    $("#forget").hidden = isLocal;
    const sw = $("#switch");
    sw.hidden = !native || !(isLocal || (L.state && L.state.built));
    sw.textContent = isLocal ? (L.remote ? `Use ${L.remote.name}` : "Connect to a Mac") : "Run on this phone";
    menu.showModal();
  });
  /* The server's name and address, once when they are the same text. */
  function linkLabel(link) {
    const where = link.base.replace(/^https?:\/\//, "");
    return link.name && link.name !== where && link.name !== link.base ? `${link.name} - ${where}` : where;
  }
  $("#menu-settings").addEventListener("click", () => { menu.close(); show("settings"); });
  // A tap on the scrim closes the sheet; the handle drags it down to close.
  menu.addEventListener("click", (e) => {
    const r = menu.getBoundingClientRect();
    if (e.clientY < r.top || e.clientY > r.bottom || e.clientX < r.left || e.clientX > r.right) menu.close();
  });
  {
    const handle = $("#menu-handle");
    let from = null;
    handle.addEventListener("pointerdown", (e) => {
      from = e.clientY;
      handle.setPointerCapture(e.pointerId);
      menu.style.transition = "none";
    });
    handle.addEventListener("pointermove", (e) => {
      if (from !== null) menu.style.transform = `translateY(${Math.max(0, e.clientY - from)}px)`;
    });
    const release = (e) => {
      if (from === null) return;
      const dy = e.clientY - from;
      from = null;
      menu.style.transition = "";
      menu.style.transform = "";
      if (dy > 80) menu.close();
    };
    handle.addEventListener("pointerup", release);
    handle.addEventListener("pointercancel", release);
  }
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

  document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => {
    if (!tabAvailable(t.dataset.view)) { toast(TAB_WHY[t.dataset.view]); return; }
    show(t.dataset.view);
  }));

  /* ---- agent ----
     A coding agent on the linked computer, through its /agent API: the
     computer runs it in a folder there, this page shows its transcript and
     answers its questions. Sessions live on the computer, so the window and
     this page see the same ones. In local mode the phone runs its own agent
     with its own model and answers the same calls (phone_local_agent). */

  const A = { kinds: null, list: [], active: "", synced: 0, opening: 0, frame: 0, error: "", base: "" };
  const agentLog = $("#agent-log");
  const agentPin = window.chatCore.follow(agentLog);
  let agentShown; // the session the log is showing
  const agentC = (() => {
    agentLog.insertAdjacentHTML("afterend", window.Composer.html({ id: "agent", placeholder: "Message the agent", enter: "newline", mic: true, talk: true }));
    return window.Composer.mount($("#agent-form"), {
      enter: "newline",
      maxHeight: () => window.innerHeight * 0.4,
      onSend: (text) => { agentPin.stick(); agentSend(text); },
      onStop: () => {
        const s = agentCurrent();
        if (s && s.key != null) api.agent("POST", "/agent/cancel", { key: s.key }).catch((err) => toast(errText(err), { kind: "error" }));
      },
      onOpt: (id, v) => choose(agentCurrent(), id, v),
      // The session's choices open over the composer; with none, the sheet.
      onPill: (c) => {
        if (choices(agentCurrent()).length) { c.pop.show(!c.pop.open); return; }
        $("#agent-mcp").value = S.prefs.agentMcp || "";
        paintSheet();
        sheet.showModal();
      },
      voice: { key: "agent", talk: () => agentTalk() },
    });
  })();
  window.agentCore.wireFolds(agentLog, agentCurrent);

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
    const raw = s ? (s.st.agent && s.st.agent.name) || s.name || "" : (L.state && L.state.model) || "";
    return AC.pillText(choices(s), raw);
  }

  function agentPaint() {
    const s = agentCurrent();
    const phone = S.mode === "local";
    $("#agent-title-text").textContent = s ? s.title : "New session";
    // A phone session's name ends with its model, which the button shows as it is now.
    const who = s && ((s.st.agent && s.st.agent.name) || s.name);
    const u = s && s.st.usage;
    const pc = u && u.size ? Math.min(100, Math.round((100 * u.used) / u.size)) : 0;
    $("#agent-title-sub").textContent = s
      ? [s.st.ended ? "Ended" : s.st.busy ? "Working" : phone ? who.replace(/\s*\([^)]*\)\s*$/, "") : who, phone ? "" : s.cwd, pc ? `${pc}% of ${AC.kTokens(u.size)}` : ""].filter(Boolean).join(" · ")
      : phone ? "Phone agent" : S.link ? `On ${S.link.name}` : "";
    // The context in use is a line under the head, which takes no room of its own.
    const ctx = $("#agent-ctx");
    ctx.hidden = !pc;
    ctx.classList.toggle("full", pc >= 85);
    $("#agent-ctx-fill").style.width = `${pc}%`;
    const opts = choices(s);
    agentC.setPill(pillText(s), s ? !!s.st.ended : !draftOpts().length);
    agentC.setPop(AC.groups(opts));
    agentC.setBusy(!!(s && s.st.busy && s.key != null));
    if (sheet.open) paintSheet();
    const switched = agentShown !== s;
    if (switched && agentShown) agentScrolls.set(agentShown, agentPin.save());
    agentShown = s;
    if (switched) agentLog.replaceChildren();
    if (!s) {
      window.chatCore.morph(agentLog, emptyHtml());
      return;
    }
    AC.paint(agentLog, s.st, s.cwd);
    if (switched) agentPin.restore(agentScrolls.get(s));
    else agentPin.after();
  }
  const agentScrolls = new WeakMap();

  function emptyHtml() {
    const k = A.kinds || { agents: [], missing: [] };
    const err = A.error ? `<div class="error" role="alert">${esc(A.error)}</div>` : "";
    const notes = (k.missing || []).map((m) => `<p class="faint small">${esc(m)}</p>`).join("");
    if (S.mode === "local") {
      const n = (S.prefs.agentMcp || "").split("\n").filter((l) => l.trim()).length;
      const tries = ["What can you do?", "Where am I, and how is the battery?", "Read a web page and sum it up", "Make a shopping list in a file"];
      return `<div class="agent-empty" data-key="empty">
        <div class="hello">What should I do?</div>
        <p class="muted small">Runs on this phone with ${esc((L.state && L.state.model) || "the model from the Models tab")}: files in its own folder, web pages, a calculator and JavaScript, the phone's location, battery and speech${n ? `, and ${n} MCP server${n > 1 ? "s" : ""}` : ""}. It asks before a web page, an MCP tool, the location or a deletion.</p>
        ${err}${notes}
        <div class="suggest">${tries.map((t) => `<button type="button" class="chip-btn" data-say="${esc(t)}">${esc(t)}</button>`).join("")}</div>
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
    return `<div class="agent-empty" data-key="empty">
        <div class="hello">What should the agent do?</div>
        <p class="muted small">It runs on ${esc(S.link ? S.link.name : "the computer")}, in a folder there: reads and edits files and runs commands with the model the computer serves. It asks here before a shell command; edits show up as diffs.</p>
        ${err}
        ${k.agents.length ? `<label><span class="label">Agent</span><select id="agent-kind">${k.agents.map((a) => `<option value="${esc(a.id)}"${a.id === choice ? " selected" : ""}>${esc(a.name)}</option>`).join("")}</select></label>
        <label><span class="label">Folder on the computer</span><input id="agent-cwd" autocapitalize="none" autocorrect="off" spellcheck="false" placeholder="${esc(k.cwd || "home folder")}" value="${esc(S.prefs.agentCwd || "")}"></label>` : ""}
        ${notes}
      </div>`;
  }

  /* The session's choices (the phone's models, how long it thinks) are the
     composer's popover: one tap each. */
  async function choose(s, opt, value) {
    if (opt === "thinking" && S.mode === "local") { S.prefs.agentThinking = value; savePrefs(); }
    if (s) await setOption(s, opt, value);
    else if (opt === "model") {
      try { await core.invoke("phone_local_use", { id: value }); } catch (err) { toast(errText(err), { kind: "error" }); }
    }
    if (opt === "model" && S.mode === "local") await localRefresh();
    agentPaint();
  }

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
    } catch (err) { toast(errText(err), { kind: "error" }); }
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

  /* Talk: a voice conversation with OpenAI's realtime model (`ui/realtime.js`,
     run by `ui/voice.js`) on this phone's own OpenAI key, from the chat or the
     agent. No sheet: the wave button lights up, its bars move with the voices,
     and a second tap ends it; the input's placeholder says what it does. In the
     chat the words land as messages and the chat on screen is its context. In
     the agent the voice is the agent's: what needs doing it hands to the
     session on screen (`ask_agent`), whose model and tools do it there, and it
     says the answer. */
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
    while (s.st.busy && window.Voice.talking()) await new Promise((r) => setTimeout(r, 300));
    const items = s.st.items;
    let from = items.length;
    while (from > 0 && items[from - 1].type !== "user") from--;
    const words = items.slice(from).filter((i) => i.type === "text" || (i.type === "note" && i.level === "err")).map((i) => i.text).join("\n").trim();
    return (words || "The agent finished without saying anything.").slice(0, 6000);
  }
  // The agent session's talk so far, for the voice to go on from it.
  function agentSoFar() {
    const s = agentCurrent();
    return (s ? s.st.items : [])
      .filter((i) => i.type === "user" || i.type === "text")
      .map((i) => ({ role: i.type === "user" ? "user" : "assistant", content: i.text }));
  }
  function agentTalk() {
    return {
      instructions: window.Realtime.context(agentSoFar(), 6000, window.Realtime.AGENT_VOICE),
      tools: [window.Realtime.ASK_AGENT],
      call: (name, args) => (name === "ask_agent" ? askAgent(String(args.request || "")) : "There is no such function."),
    };
  }
  function chatTalk() {
    const heard = new Map();
    const said = new Map();
    let at = -1;
    return {
      instructions: window.Realtime.context(S.msgs),
      on: (ev) => {
        if (ev.kind === "turn") at = S.msgs.length;
        else if (ev.kind === "you" || ev.kind === "reply") {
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
        } else if (ev.kind === "closed") persist();
      },
    };
  }
  window.Voice.refresh();

  $("#agent-title").addEventListener("click", () => {
    $("#agent-mcp").value = S.prefs.agentMcp || "";
    paintSheet();
    sheet.showModal();
  });
  $("#agent-new").addEventListener("click", () => { A.active = ""; agentPaint(); agentC.focus(); });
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
    else if (t) core.invoke("phone_pet", { action: t.dataset.tachy }).catch((err) => toast(errText(err), { kind: "error" }));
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
    api.agent("POST", "/agent/answer", { key: s.key, id, option: b.dataset.opt }).catch((err) => toast(errText(err), { kind: "error" }));
  });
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
    card.classList.remove("loading");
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
      // Only Android 17 and later report this (older ones leave the network open).
      ...(st.localNetwork === undefined ? [] : [{ id: "local_network", title: "Local network", ok: !!st.localNetwork,
        text: "To find a shared computer and talk to it over Wi-Fi. Without it Android blocks the connection and the computer looks away.",
        act: asked("local_network"), go: () => setupAsk("local_network") }]),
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
    try { SU.state = await core.invoke("phone_setup", { action: "ask", what }); } catch (err) { toast(errText(err), { kind: "error" }); }
    paintSetup();
  }

  function setupOpen(what) {
    core.invoke("phone_setup", { action: "open", what }).catch((err) => toast(errText(err), { kind: "error" }));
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
    const note = modelNote(m, loading, partial);
    const bar = loading || partial ? `<div class="progress"><span style="width:${pct(m.have, m.bytes)}%"></span></div>` : "";
    const err = M.errors[m.id] ? `<div class="error">${esc(M.errors[m.id])}</div>` : "";
    return `<div class="model${active ? " on" : ""}" data-id="${esc(m.id)}">
      <div class="row"><b>${esc(m.name)}</b><span class="spacer"></span><span class="tags">${tags}</span></div>
      <small>${esc(meta)}</small>${bar}${err}
      <div class="row"><span class="faint small note">${esc(note)}</span><span class="spacer"></span>${del}${main}</div>
    </div>`;
  }
  const pct = (have, bytes) => Math.min(100, (have / bytes) * 100).toFixed(1);
  const modelNote = (m, loading, partial) => m.ready ? "On the phone"
    : loading ? share(m.have, m.bytes)
    : partial ? `Paused at ${share(m.have, m.bytes)}` : "";

  /* The list is rebuilt only when what a row shows changes (ready, active,
     which one downloads); a progress event moves the bar and the note of the
     row alone, so a button under a finger is not replaced 2.5 times a second. */
  function modelsShape(st) {
    return JSON.stringify([st.active, st.download, st.problem, st.runtime, M.armed,
      st.models.map((m) => [m.id, m.ready, m.have > 0, m.fit, !!M.errors[m.id], M.errors[m.id]]),
      (st.cloud || []).map((m) => m.id)]);
  }
  function setOptions(sel, html, value) {
    if (sel.dataset.html !== html) { sel.innerHTML = html; sel.dataset.html = html; }
    if (document.activeElement !== sel) sel.value = value;
  }

  function paintModels() {
    const st = L.state;
    if (!st) return;
    $("#ph-memory").textContent = st.memory ? `${gb(st.memory)} GB` : "-";
    $("#ph-storage").textContent = st.storage_free != null ? `${gb(st.storage_free)} GB` : "-";
    const sel = $("#local-backend");
    const opts = ["auto", ...st.devices.map((d) => d.name)];
    setOptions(sel, opts.map((v) => `<option value="${esc(v)}">${esc(deviceLabel(v))}</option>`).join(""), opts.includes(st.backend) ? st.backend : "auto");
    // The device choice is llama.cpp's; tachyon's runtime runs on the CPU.
    $("#local-backend-row").hidden = !!st.problem || st.devices.length < 2 || st.runtime === "tachyon";
    const ctx = $("#local-context");
    const sizes = st.contexts || [];
    setOptions(ctx, sizes.map((n) => `<option value="${n}">${n / 1024}K tokens</option>`).join(""), String(st.context));
    $("#local-context-row").hidden = $("#local-context-hint").hidden = !!st.problem || !sizes.length;
    $("#models-hint").textContent = st.problem
      || "Chats on this phone run on the active model. The fit is an estimate against the phone's memory; a model that does not fit makes Android close other apps, or this one.";
    const shape = modelsShape(st);
    if (M.shape !== shape) {
      M.shape = shape;
      $("#models-list").innerHTML = st.models.map(modelRow).join("") + (st.cloud || []).map(cloudRow).join("");
      return;
    }
    for (const m of st.models) {
      const row = $(`#models-list .model[data-id="${CSS.escape(m.id)}"]`);
      if (!row) continue;
      const bar = row.querySelector(".progress span");
      if (bar) bar.style.width = `${pct(m.have, m.bytes)}%`;
      const note = row.querySelector(".note");
      if (note) note.textContent = modelNote(m, st.download === m.id, m.have > 0 && !m.ready);
    }
  }

  /* Cloud models live under Settings, with Tachy's voices. */
  function mountCloud() {
    if (M.cloud || !native || !window.CloudUI) return;
    M.cloud = window.CloudUI.mount($("#cloud-panel"), {
      invoke: (cmd, args) => core.invoke(cmd, args),
      say: (text, bad) => (bad ? modelsError(text) : toast(text)),
      changed: () => { localRefresh(); window.Voice.refresh(); },
    });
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
      <div class="row"><span class="faint small note">${esc(note)}</span><span class="spacer"></span>${listen}${del}${main}</div>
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
    // A download's progress moves the bar and the note of its row; the list is rebuilt only when a row changes.
    const shape = JSON.stringify([V.state.voices.map((v) => [v.id, v.present, v.chosen, v.have > 0, v.downloading]), V.dl && V.dl.id, V.armed, V.playing, speaks]);
    if (V.shape === shape) {
      const dl = V.dl && $(`#voices-list .model[data-id="${CSS.escape(V.dl.id)}"]`);
      const v = dl && V.state.voices.find((x) => x.id === V.dl.id);
      if (dl && v) {
        const bar = dl.querySelector(".progress span");
        if (bar) bar.style.width = `${pct(V.dl.have, v.bytes)}%`;
        const note = dl.querySelector(".note");
        if (note) note.textContent = `${Math.floor((V.dl.have / v.bytes) * 100)}% of ${Math.round(v.bytes / 1e6)} MB`;
      }
      return;
    }
    V.shape = shape;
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
        toast(errText(err), { kind: "error" });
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
