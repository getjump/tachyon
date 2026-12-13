// Tachy: a creature that floats over other apps, and the panel to talk with it.
// The Rust side owns the truth and pushes whole views; this page only draws them
// and reports what the user did.
(() => {
  "use strict";

  const tauri = window.__TAURI__;
  const $ = (id) => document.getElementById(id);
  const el = {
    creature: $("creature"), panel: $("panel"), status: $("status"), log: $("log"),
    mic: $("b-mic"), sound: $("b-sound"), fresh: $("b-new"), hide: $("b-hide"),
    talk: $("b-talk"), app: $("b-app"),
    chip: $("chip"), pills: $("pills"), heard: $("heard"), ask: $("ask"), act: $("act"),
  };
  const STATES = ["idle", "listening", "thinking", "working", "speaking", "asking", "done", "sleeping"];
  const HOLD_MS = 450;
  const DRAG_PX = 4;
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

  let view = null;
  let pinned = true; // the log follows new text until the user scrolls up
  let pillsOpen = false;
  let notes = []; // errors from invoke, shown after the view's own items
  const answered = new Set(); // permission requests already clicked, until the view drops them

  // --- Rust side ---------------------------------------------------------

  async function call(name, args) {
    try {
      return await tauri.core.invoke(name, args);
    } catch (e) {
      addNote(typeof e === "string" ? e : (e && e.message) || String(e));
      return undefined;
    }
  }

  function addNote(text) {
    notes = notes.concat({ kind: "note", text, error: true }).slice(-3);
    if (view) renderItems();
  }

  // --- the creature ------------------------------------------------------

  function renderCreature(v) {
    const state = STATES.includes(v.state) ? v.state : "idle";
    const cls = "tachy s-" + state + (v.muted ? " is-muted" : "") + (v.news ? " has-news" : "")
      + (voiced && state === "speaking" ? " voiced" : "");
    if (el.creature.className !== cls) el.creature.className = cls;
    const label = "Tachy, " + state;
    if (el.creature.getAttribute("aria-label") !== label) el.creature.setAttribute("aria-label", label);
    const lvl = state === "listening" ? Math.min(1, Math.max(0, +v.level || 0)) : 0;
    if (Math.abs(lvl - (renderCreature.lvl || 0)) > 0.02) {
      renderCreature.lvl = lvl;
      el.creature.style.setProperty("--lvl", lvl.toFixed(2));
    }
  }

  // The mouth follows the loudness of the voice in the speakers
  // ("tachy-mouth"): it moves only while the voice is heard, and a quarter
  // second of quiet closes it into its smile.
  let voiced = false;
  let quietAt = 0;
  let quietTimer = 0;
  function mouthTo(level) {
    el.creature.style.setProperty("--mouth", Math.min(1, Math.max(0, level)).toFixed(2));
    if (level > 0.04) quietAt = performance.now() + 250;
    clearTimeout(quietTimer);
    const left = quietAt - performance.now();
    if (left > 0) quietTimer = setTimeout(() => mouthTo(0), left + 10);
    if ((left > 0) !== voiced) {
      voiced = left > 0;
      if (view) renderCreature(view);
    }
  }

  // Blinks and glances are random, so it does not look like a loop.
  const rand = (a, b) => a + Math.random() * (b - a);
  const eyes = el.creature.querySelector(".ey");
  const calm = () => !reduceMotion.matches && !document.hidden;

  function blink() {
    const s = view ? view.state : "idle";
    if (calm() && s !== "working" && s !== "done" && s !== "sleeping" && eyes.animate) {
      const one = () => eyes.animate(
        [{ transform: "scaleY(1)" }, { transform: "scaleY(0.08)" }, { transform: "scaleY(1)" }],
        { duration: 150, easing: "ease-in-out" });
      one();
      if (Math.random() < 0.15) setTimeout(one, 260);
    }
    setTimeout(blink, rand(2200, 6400));
  }

  function glance() {
    const set = (x, y) => {
      el.creature.style.setProperty("--lx", x);
      el.creature.style.setProperty("--ly", y);
    };
    if (calm()) {
      const x = [-5, 5, -5, 5, 0][Math.floor(Math.random() * 5)];
      set(x, x === 0 ? rand(-2, 1) : x < 0 ? 1 : -1);
      setTimeout(() => set(0, 0), rand(900, 2400));
    }
    setTimeout(glance, rand(3000, 7500));
  }

  // --- gestures on the creature -----------------------------------------

  let press = null; // {x, y, timer, held}
  let swallowed = false;

  function endHold() {
    if (press && press.held) {
      press.held = false;
      call("tachy_listen", { on: false });
    }
  }

  function startDrag() {
    try {
      const p = tauri.window.getCurrentWindow().startDragging();
      if (p && p.catch) p.catch(() => {});
    } catch (_) { /* not in a window */ }
  }

  el.creature.addEventListener("mousedown", (e) => {
    if (e.button !== 0) return;
    e.preventDefault();
    const p = { x: e.clientX, y: e.clientY, held: false, timer: 0 };
    // A busy agent is not interrupted by a stray hold; the stop button is for that.
    p.timer = setTimeout(() => {
      if (press === p && !(view && view.working)) {
        p.held = true;
        call("tachy_listen", { on: true });
      }
    }, HOLD_MS);
    press = p;
  });

  window.addEventListener("mousemove", (e) => {
    if (!press || press.held) return;
    if (Math.hypot(e.clientX - press.x, e.clientY - press.y) > DRAG_PX) {
      clearTimeout(press.timer);
      press = null; // the OS owns the pointer from here; no mouseup will come
      startDrag();
    }
  });

  window.addEventListener("mouseup", (e) => {
    if (!press || e.button !== 0) return;
    const p = press;
    press = null;
    clearTimeout(p.timer);
    if (p.held) {
      call("tachy_listen", { on: false });
    } else {
      toggle();
    }
  });

  // Losing focus mid-hold must not leave the mic open.
  window.addEventListener("blur", () => {
    if (!press) return;
    clearTimeout(press.timer);
    endHold();
    press = null;
  });

  el.creature.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggle(); }
  });

  function setOpen(open) {
    if (view) view.open = open;
    document.body.classList.toggle("open", open);
    if (!open) { pillsOpen = false; renderChoices(); }
    call("tachy_layout", { open });
    if (open) {
      talkReady(); // a key for it may have been added since
      pinned = true;
      setTimeout(() => { el.ask.focus(); scrollDown(); }, 30);
    }
  }
  function toggle() { setOpen(!(view && view.open)); }

  // --- the panel -----------------------------------------------------------

  el.hide.addEventListener("click", () => setOpen(false));
  el.app.addEventListener("click", () => call("tachy_open_app"));
  el.fresh.addEventListener("click", () => {
    notes = [];
    answered.clear();
    pinned = true;
    call("tachy_new");
  });
  el.mic.addEventListener("click", () => {
    const on = !(view && view.listening);
    if (view) view.listening = on;
    renderHead(view || {});
    call("tachy_mic", { on });
  });
  el.sound.addEventListener("click", () => {
    const on = !!(view && view.muted); // muted now, so this turns reading aloud on
    if (view) { view.muted = !on; renderCreature(view); }
    renderHead(view || {});
    call("tachy_sound", { on });
  });

  function renderHead(v) {
    el.status.textContent = v.status || "";
    el.mic.classList.toggle("on", !!v.listening);
    el.mic.setAttribute("aria-pressed", String(!!v.listening));
    el.sound.classList.toggle("warn", !!v.muted);
    el.sound.setAttribute("aria-pressed", String(!v.muted));
    const tip = v.muted ? "Answers are not read aloud" : "Read answers aloud";
    el.sound.title = tip;
    el.sound.setAttribute("aria-label", tip);
    document.body.classList.toggle("listening", v.state === "listening");
  }

  // Light Markdown, built as DOM nodes so nothing from the agent is parsed as HTML.
  const INLINE = /`([^`]+)`|\*\*([^*]+)\*\*|\[([^\]]+)\]\(([^)\s]+)\)|\*([^*\s][^*]*)\*|(https?:\/\/[^\s<>)]+)/g;

  function inline(parent, text) {
    let at = 0;
    for (const m of text.matchAll(INLINE)) {
      if (m.index > at) parent.append(text.slice(at, m.index));
      let n;
      if (m[1] !== undefined) { n = document.createElement("code"); n.textContent = m[1]; }
      else if (m[2] !== undefined) { n = document.createElement("strong"); n.textContent = m[2]; }
      else if (m[3] !== undefined) { n = document.createElement("span"); n.className = "link"; n.title = m[4]; n.textContent = m[3]; }
      else if (m[5] !== undefined) { n = document.createElement("em"); n.textContent = m[5]; }
      else { n = document.createElement("span"); n.className = "link"; n.textContent = m[6]; }
      parent.append(n);
      at = m.index + m[0].length;
    }
    if (at < text.length) parent.append(text.slice(at));
  }

  function markdown(root, src) {
    const lines = src.replace(/\r\n?/g, "\n").split("\n");
    const out = [];
    let para = [];
    let list = null;
    const flushPara = () => {
      if (!para.length) return;
      const p = document.createElement("p");
      inline(p, para.join("\n"));
      out.push(p);
      para = [];
    };
    const flushList = () => { if (list) { out.push(list); list = null; } };
    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      const fence = /^\s*```/.test(line);
      if (fence) {
        flushPara(); flushList();
        const code = [];
        for (i++; i < lines.length && !/^\s*```/.test(lines[i]); i++) code.push(lines[i]); // an open fence is still a block while streaming
        const pre = document.createElement("pre");
        const c = document.createElement("code");
        c.textContent = code.join("\n");
        pre.append(c);
        out.push(pre);
        continue;
      }
      const item = /^\s*([-*+]|\d+[.)])\s+(.*)$/.exec(line);
      if (item) {
        flushPara();
        const tag = /\d/.test(item[1]) ? "ol" : "ul";
        if (!list || list.tagName.toLowerCase() !== tag) { flushList(); list = document.createElement(tag); }
        const li = document.createElement("li");
        inline(li, item[2]);
        list.append(li);
        continue;
      }
      flushList();
      if (!line.trim()) { flushPara(); continue; }
      const head = /^#{1,6}\s+(.*)$/.exec(line);
      if (head) {
        flushPara();
        const p = document.createElement("p");
        p.className = "h";
        inline(p, head[1]);
        out.push(p);
        continue;
      }
      para.push(line);
    }
    flushPara(); flushList();
    root.replaceChildren(...out);
  }

  // The log is reconciled by position and kind: a streaming view touches only the node that changed.
  function makeNode(it) {
    const d = document.createElement("div");
    switch (it.kind) {
      case "user": d.className = "msg user"; break;
      case "answer": d.className = "msg answer md"; break;
      case "tool": {
        d.className = "tool";
        const dot = document.createElement("span"); dot.className = "dot";
        const t = document.createElement("span"); t.className = "t";
        d.append(dot, t);
        break;
      }
      case "ask": d.className = "ask"; break;
      default: d.className = "msg note";
    }
    d.dataset.kind = it.kind;
    return d;
  }

  function fillNode(d, it) {
    const sig = JSON.stringify(it) + (it.kind === "ask" && answered.has(it.id) ? "|answered" : "");
    if (d._sig === sig) return;
    d._sig = sig;
    switch (it.kind) {
      case "user": d.textContent = it.text || ""; break;
      case "answer":
        markdown(d, it.text || "");
        d.classList.toggle("live", it.done === false);
        break;
      case "tool":
        d.dataset.status = it.status || "pending";
        d.lastChild.textContent = it.title || "";
        d.title = it.title || "";
        break;
      case "ask": {
        const q = document.createElement("div"); q.className = "q"; q.textContent = it.title || "Permission";
        const opts = document.createElement("div"); opts.className = "opts";
        const done = answered.has(it.id);
        for (const o of it.options || []) {
          const b = document.createElement("button");
          b.type = "button";
          b.textContent = o.name;
          b.disabled = done;
          if (/^allow/.test(o.kind || "")) b.className = "allow";
          else if (/^reject/.test(o.kind || "")) b.className = "reject";
          b.addEventListener("click", () => {
            answered.add(it.id);
            fillNode(d, it);
            call("tachy_answer", { id: it.id, option: o.id });
          });
          opts.append(b);
        }
        d.replaceChildren(q, opts);
        break;
      }
      default:
        d.textContent = it.text || "";
        d.classList.toggle("err", !!it.error);
    }
  }

  function renderItems() {
    const items = (view.items || []).concat(notes);
    const kids = el.log.children;
    for (let i = 0; i < items.length; i++) {
      let n = kids[i];
      if (!n || n.dataset.kind !== items[i].kind) {
        const fresh = makeNode(items[i]);
        if (n) n.replaceWith(fresh); else el.log.append(fresh);
        n = fresh;
      }
      fillNode(n, items[i]);
    }
    while (kids.length > items.length) kids[kids.length - 1].remove();
    if (pinned) scrollDown();
  }

  function scrollDown() { el.log.scrollTop = el.log.scrollHeight; }
  el.log.addEventListener("scroll", () => {
    pinned = el.log.scrollHeight - el.log.scrollTop - el.log.clientHeight < 40;
  }, { passive: true });

  // --- model and thinking choices ---------------------------------------

  const current = (o) => {
    const v = (o.values || []).find((x) => x.value === o.value);
    return v ? v.name : o.value || "";
  };

  function renderChoices() {
    const c = view && view.choices;
    const opts = (c && c.options) || [];
    const text = [c && c.agent].concat(opts.map(current)).filter(Boolean).join(" · ");
    el.chip.hidden = !text;
    el.chip.textContent = text;
    el.chip.setAttribute("aria-expanded", String(pillsOpen));
    el.pills.hidden = !pillsOpen || !opts.length;
    if (el.pills.hidden) { el.pills.replaceChildren(); el.pills._sig = ""; return; }
    const sig = JSON.stringify(opts);
    if (el.pills._sig === sig) return;
    el.pills._sig = sig;
    const parts = [];
    for (const o of opts) {
      const lbl = document.createElement("div"); lbl.className = "lbl"; lbl.textContent = o.name || o.id;
      const vals = document.createElement("div"); vals.className = "vals";
      for (const v of o.values || []) {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "pill" + (v.value === o.value ? " on" : "");
        b.textContent = v.name;
        b.addEventListener("click", () => {
          o.value = v.value; // shown at once; the next view carries the real choice
          el.pills._sig = "";
          renderChoices();
          call("tachy_option", { option: o.id, value: v.value });
        });
        vals.append(b);
      }
      parts.push(lbl, vals);
    }
    el.pills.replaceChildren(...parts);
  }
  el.chip.addEventListener("click", () => { pillsOpen = !pillsOpen; renderChoices(); });

  // --- input and the one action button -----------------------------------

  function mode() {
    if (view && view.working) return "stop";
    if (el.ask.value.trim()) return "send";
    return "mic";
  }

  function renderAction() {
    const m = mode();
    const live = !!view && view.state === "listening";
    el.act.dataset.mode = m;
    el.act.classList.toggle("live", live && m === "mic");
    el.act.setAttribute("aria-label", m === "stop" ? "Stop the answer" : m === "send" ? "Send" : live ? "Stop listening and send" : "Talk to Tachy");
  }

  function send() {
    const text = el.ask.value.trim();
    if (!text) return;
    el.ask.value = "";
    pinned = true;
    renderAction();
    call("tachy_say", { text });
  }

  el.act.addEventListener("click", () => {
    const m = mode();
    if (m === "stop") call("tachy_stop");
    else if (m === "send") send();
    else call("tachy_listen", { on: !(view && view.state === "listening") });
  });
  el.ask.addEventListener("input", renderAction);
  el.ask.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); }
  });

  // --- talk by voice ------------------------------------------------------

  /* A voice conversation with OpenAI (realtime.js). The voice is Tachy's:
     what needs doing it hands to Tachy's agent (`tachy_ask`), which sees and
     uses the screen, and it says the answer. Tachy's own ears and voice rest
     meanwhile (`tachy_talk`). The wave button lights and its bars move. */
  const VOICE = "You are the voice of Tachy, a small helper on the user's computer: you hear the user and speak for Tachy, which can see and use the computer's screen. For anything beyond conversation, call ask_agent with the user's request in full and, before it answers, say in a few words that you are on it. When it answers, tell the user the result briefly and naturally, in the language the user speaks; do not read long lists, links or code aloud.";
  const BAR_MAX = [2.6, 1.6, 1.25, 1.6, 2.6];
  const talk = { ready: false, session: null, state: "", level: 0 };

  function paintTalk() {
    const on = !!talk.state;
    el.talk.hidden = !talk.ready && !on;
    el.talk.classList.toggle("on", on);
    el.talk.setAttribute("aria-pressed", String(on));
    const tip = on ? `End the voice conversation (${talk.state.toLowerCase()})` : "Talk by voice";
    el.talk.title = tip;
    el.talk.setAttribute("aria-label", tip);
    el.ask.placeholder = on ? `${talk.state}...` : "Ask Tachy, or just talk";
    if (!on) el.talk.querySelectorAll("path").forEach((p) => { p.style.transform = ""; });
  }
  function talkBars(level) {
    talk.level = talk.level * 0.6 + level * 0.4;
    const t = performance.now() / 260;
    el.talk.querySelectorAll("path").forEach((p, i) => {
      const idle = 0.55 + 0.18 * Math.sin(t + i * 1.1);
      const live = talk.level * (0.75 + 0.25 * Math.sin(t * 2.3 + i * 2));
      p.style.transform = `scaleY(${Math.min(BAR_MAX[i], idle + live * BAR_MAX[i]).toFixed(3)})`;
    });
  }
  function talkState(s) {
    talk.state = s;
    paintTalk();
  }
  function talkEnd() {
    talk.session?.stop();
    talk.session = null;
    talkState("");
    call("tachy_talk", { on: false });
  }
  async function talkStart() {
    if (talk.session || talk.state) return talkEnd();
    const items = (view && view.items) || [];
    const soFar = items
      .filter((i) => i.kind === "user" || i.kind === "answer")
      .map((i) => ({ role: i.kind === "user" ? "user" : "assistant", content: i.text || "" }));
    talkState("Connecting");
    await call("tachy_talk", { on: true });
    const session = await window.Realtime.start({
      invoke: (c, a) => tauri.core.invoke(c, a),
      instructions: window.Realtime.context(soFar, 6000, VOICE),
      // The phone's words do not fit here: this agent has the Mac's screen.
      tools: [{ ...window.Realtime.ASK_AGENT, description: "Hands a request to Tachy's agent, which sees every window on this Mac's screen and can click, type, press keys, scroll and open apps there, fetch pages and run JavaScript; it answers in text. Use it for anything beyond conversation: anything on the screen or in the user's apps, doing something, looking something up, or facts you are not sure of." }],
      call: (name, args) => (name === "ask_agent"
        ? tauri.core.invoke("tachy_ask", { text: String(args.request || "") }).catch((e) => String(e))
        : "There is no such function."),
      on: (ev) => {
        if (ev.kind === "level") talkBars(Math.max(ev.you, ev.them));
        else if (ev.kind === "state") { if (talk.state) talkState(ev.text); }
        else if (ev.kind === "error") addNote(ev.message);
        else if (ev.kind === "closed") { talk.session = null; if (talk.state) talkEnd(); }
      },
    });
    // Ended with a tap while it was still connecting: the call that came up goes too.
    if (session && talk.state) talk.session = session;
    else session?.stop();
  }
  async function talkReady() {
    if (!tauri || !window.Realtime) return;
    try { talk.ready = !!(await tauri.core.invoke("cloud_state")).talk?.ready; } catch { talk.ready = false; }
    paintTalk();
  }
  el.talk.addEventListener("click", talkStart);

  // --- one view at a time ------------------------------------------------

  let seq = 0;
  function render(v) {
    if (!v || typeof v !== "object") return;
    seq++;
    view = v;
    // Keep the open flag the user just set until Rust confirms it with its own.
    document.body.classList.toggle("open", !!v.open);
    renderCreature(v);
    renderHead(v);
    const live = new Set((v.items || []).filter((i) => i.kind === "ask").map((i) => i.id));
    for (const id of answered) if (!live.has(id)) answered.delete(id);
    const heard = v.heard || "";
    el.heard.hidden = !heard;
    if (el.heard.textContent !== heard) el.heard.textContent = heard;
    renderItems();
    renderChoices();
    renderAction();
  }

  async function start() {
    if (!tauri) { document.body.classList.add("open"); return; }
    await tauri.event.listen("tachy", (e) => render(e.payload));
    await tauri.event.listen("tachy-mouth", (e) => mouthTo(+e.payload || 0));
    const before = seq;
    const first = await call("tachy_ready");
    if (seq === before) render(first); // an event that raced ahead is newer than this
    talkReady();
  }

  document.addEventListener("contextmenu", (e) => { if (!e.target.closest("#log, #ask")) e.preventDefault(); });
  blink();
  glance();
  start();
})();
