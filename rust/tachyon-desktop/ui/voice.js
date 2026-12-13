"use strict";

/* The one voice module of every surface: the window's Chat and Agent pages,
   the phone page (the Android app, and a phone browser over Share) and
   Tachy's panel. It owns what the user sees of the microphone: one state
   machine, one way to paint it on the buttons, one place for errors and
   timers. What differs between surfaces is only how the sound gets in:

   Dictation (speech into the message box)
     desktop     `voice_dictate` (a Channel of `{text}`, `{hearing}`, `{done}`,
                 `{error}`), until the button is pressed again or released
     phone app   `phone_dictate`: one phrase, Tachy's ears or the phone's
                 recognizer
     browser     the browser's own SpeechRecognition, one phrase; the share
                 server has no speech endpoint
   Talk (a spoken conversation with OpenAI, `ui/realtime.js`)
     any surface with the app's Rust side (it makes the call's key);
     a plain browser has no way to get one, so it has no talk button.

   Phases of the one session at a time (the microphone is one device):
     idle, starting, listening, hearing (speech heard), transcribing (a
     phrase is being turned into text), thinking, working (a tool runs) and
     speaking (the last three are talk), stopping (a stop was asked, the last
     phrase may still arrive), and error (shown for a few seconds after a
     session failed; the message also reaches the surface's own toast).

   `Voice.attach(target, { key, talk })` binds the buttons of one input:
   `target` is a Composer (or any `{ mic, talk, ta }`), `key` names the input
   ("chat", "agent", "tachy") and `talk()` returns what a talk session needs:
   `{ instructions, tools, call, on }` (see realtime.js; `on` gets its events
   except the per-frame levels). */
(() => {
  const errText = (e) => (typeof e === "string" ? e : (e && e.message) || String(e));

  // A stop is asked; the engine normally ends the session with its last phrase.
  const STOP_GRACE_MS = 4000;
  // The microphone closed a phrase and no text followed (noise, not speech).
  const SETTLE_MS = 2500;
  const ERROR_MS = 5000;
  // Pressed longer than this, the mic is push to talk; shorter, a toggle.
  const HOLD_MS = 350;
  // How far each bar of the wave may grow: the short outer ones most.
  const BAR_MAX = [2.6, 1.6, 1.25, 1.6, 2.6];

  const LABEL = {
    starting: { dictate: "Starting", talk: "Connecting" },
    listening: "Listening",
    hearing: "Hearing you",
    transcribing: "Transcribing",
    thinking: "Thinking",
    working: "Working",
    speaking: "Speaking",
    stopping: "Stopping",
  };
  const label = (mode, phase) => {
    const l = LABEL[phase];
    return typeof l === "string" ? l : l ? l[mode] : "";
  };

  const cfg = { surface: "", toast: () => {}, rest: false, invoke: null, Channel: null, dictation: null };
  const targets = [];
  const subs = new Set();
  const timers = {};
  // `phase` is the running session's; `error` outlives it for a moment.
  const S = { phase: "idle", error: "", errKey: "", errMode: "", ready: false, level: 0 };
  let cur = null; // { mode: "dictate" | "talk", t, ctl, hard }

  // ---------- transports for dictation ----------
  // Each returns a controller `{ stop(hard) }` and reports through `io`:
  // ready(), hearing(on), text(s), error(message), done().

  // Tachy's ears on the computer: phrases stream until stopped.
  function streamed(io) {
    const ch = new cfg.Channel();
    ch.onmessage = (m) => {
      if (m.text) io.text(m.text);
      if ("hearing" in m) io.hearing(!!m.hearing);
      if (m.error) io.error(m.error);
      else if (m.done) io.done();
    };
    cfg.invoke("voice_dictate", { onEvent: ch }).then(io.ready, (e) => io.error(errText(e)));
    return { stop: () => cfg.invoke("voice_dictate_stop").catch(() => {}) };
  }

  // The Android app: one phrase, answered when it ends or `stop` is asked.
  function phrase(io) {
    cfg.invoke("phone_dictate", { action: "start" }).then(
      (r) => { const s = ((r && r.text) || "").trim(); if (s) io.text(s); io.done(); },
      (e) => io.error(errText(e)),
    );
    io.ready();
    return { stop: () => cfg.invoke("phone_dictate", { action: "stop" }).catch(() => {}) };
  }

  const SPEECH_WHY = {
    "not-allowed": "The browser may not use the microphone here: allow it for this page (browsers only allow it on https pages), or use the Tachyon app.",
    "service-not-allowed": "The browser's speech service is not available to this page.",
    "audio-capture": "No microphone was found.",
    network: "The browser's speech service could not be reached.",
    "language-not-supported": "The browser cannot recognize this language.",
  };

  // A phone browser's own recognizer, one phrase.
  function browser(io) {
    const R = window.SpeechRecognition || window.webkitSpeechRecognition;
    const r = new R();
    r.lang = navigator.language || "";
    r.interimResults = true;
    r.continuous = false;
    r.onstart = io.ready;
    r.onspeechstart = () => io.hearing(true);
    r.onresult = (e) => {
      let said = "";
      for (let i = e.resultIndex; i < e.results.length; i++) {
        if (e.results[i].isFinal) said += e.results[i][0].transcript;
        else io.hearing(true);
      }
      if (said.trim()) io.text(said.trim());
    };
    // Nothing said is not a failure.
    r.onerror = (e) => { if (e.error !== "no-speech" && e.error !== "aborted") io.error(SPEECH_WHY[e.error] || `The browser's speech recognizer failed (${e.error}).`); };
    r.onend = io.done;
    try { r.start(); } catch (e) { io.error(errText(e)); }
    return { stop: (hard) => { try { hard ? r.abort() : r.stop(); } catch { /* already ended */ } } };
  }

  // ---------- state ----------

  const emit = () => subs.forEach((f) => f());

  function setPhase(p) {
    if (!cur || S.phase === p || (S.phase === "stopping" && p !== "idle")) return;
    S.phase = p;
    paint();
    emit();
  }

  // The session is over, however it came to. False when it already was.
  function end(run) {
    if (cur !== run) return false;
    cur = null;
    clearTimeout(timers.stop);
    clearTimeout(timers.settle);
    S.phase = "idle";
    paint();
    emit();
    return true;
  }

  function clearError() {
    clearTimeout(timers.err);
    S.error = S.errKey = S.errMode = "";
    paint();
    emit();
  }

  // The one way an error reaches the user: the surface's toast, and the
  // message on the button of the input it happened in for a few seconds.
  function report(message, key, mode) {
    S.error = message;
    S.errKey = key;
    S.errMode = mode;
    clearTimeout(timers.err);
    timers.err = setTimeout(clearError, ERROR_MS);
    cfg.toast(message);
    paint();
    emit();
  }

  function fail(run, message) {
    if (!end(run)) return;
    run.hard();
    report(message, run.t.key, run.mode);
  }

  function begin(mode, t) {
    if (S.error) clearError();
    cur = { mode, t, ctl: null, hard: () => {} };
    S.phase = "idle";
    setPhase("starting");
    return cur;
  }

  // ---------- painting ----------

  function paint() {
    const busy = !!cur;
    for (const t of targets) {
      const mine = cur && cur.t === t;
      const dictating = mine && cur.mode === "dictate";
      const talking = mine && cur.mode === "talk";
      const failed = S.error && S.errKey === t.key ? S.errMode : "";
      if (t.mic) {
        const text = dictating ? `Stop dictation (${label("dictate", S.phase).toLowerCase()})` : "Dictate";
        paintButton(t.mic, { shown: !!cfg.dictation, on: dictating, hearing: dictating && S.phase === "hearing", busy: busy && !dictating, bad: failed === "dictate" ? S.error : "", text });
      }
      if (t.talk) {
        const text = talking ? `End the voice conversation (${label("talk", S.phase).toLowerCase()})` : "Talk by voice";
        paintButton(t.talk, { shown: canTalk() && (S.ready || talking), on: talking, busy: busy && !talking, bad: failed === "talk" ? S.error : "", text });
        if (!talking) t.talk.querySelectorAll("path").forEach((p) => { p.style.transform = ""; });
      }
      // The input says what it does meanwhile.
      if (mine) {
        if (t.held == null) t.held = t.ta.placeholder;
        t.ta.placeholder = `${label(cur.mode, S.phase)}...`;
      } else if (t.held != null) {
        t.ta.placeholder = t.held;
        t.held = null;
      }
    }
  }

  function paintButton(b, { shown, on, hearing, busy, bad, text }) {
    const said = bad ? `${text}. ${bad}` : text;
    b.hidden = !shown;
    b.disabled = busy;
    b.classList.toggle("on", !!on);
    b.classList.toggle("hearing", !!hearing);
    b.classList.toggle("err", !!bad);
    b.setAttribute("aria-pressed", String(!!on));
    if (b.getAttribute("aria-label") !== said) {
      b.setAttribute("aria-label", said);
      b.title = said;
    }
  }

  // Every frame while a talk session runs: each bar of the lit wave follows
  // the loudness, with a slow wave of its own so it stays alive while the
  // model thinks.
  function bars(level) {
    S.level = S.level * 0.6 + level * 0.4;
    const b = cur && cur.mode === "talk" && cur.t.talk;
    if (!b) return;
    const t = performance.now() / 260;
    b.querySelectorAll("path").forEach((p, n) => {
      const i = n % BAR_MAX.length;
      const idle = 0.55 + 0.18 * Math.sin(t + i * 1.1);
      const live = S.level * (0.75 + 0.25 * Math.sin(t * 2.3 + i * 2));
      p.style.transform = `scaleY(${Math.min(BAR_MAX[i], idle + live * BAR_MAX[i]).toFixed(3)})`;
    });
  }

  // ---------- dictation ----------

  // The phrase goes in where the caret is (or replaces the selection), with
  // a space on each side where words would touch; the caret ends after it.
  function insert(t, said) {
    const { ta } = t;
    const v = ta.value;
    const a = ta.selectionStart ?? v.length;
    const b = ta.selectionEnd ?? a;
    const before = v.slice(0, a);
    const after = v.slice(b);
    const lead = before && !/\s$/.test(before) ? " " : "";
    const tail = after && !/^\s/.test(after) ? " " : "";
    const at = before.length + lead.length + said.length + tail.length;
    const next = before + lead + said + tail + after;
    if (t.setText) t.setText(next);
    else ta.value = next;
    ta.setSelectionRange(at, at);
  }

  function dictate(t) {
    const run = begin("dictate", t);
    run.hard = () => run.ctl && run.ctl.stop(true);
    const live = (f) => (...a) => { if (cur === run) f(...a); };
    const io = {
      ready: live(() => { if (S.phase === "starting") setPhase("listening"); }),
      hearing: live((on) => {
        clearTimeout(timers.settle);
        if (on) { setPhase("hearing"); return; }
        // The phrase is closed: its text follows, unless it was only noise.
        setPhase("transcribing");
        timers.settle = setTimeout(() => { if (cur === run && S.phase === "transcribing") setPhase("listening"); }, SETTLE_MS);
      }),
      text: live((s) => {
        clearTimeout(timers.settle);
        insert(t, s);
        if (S.phase === "hearing" || S.phase === "transcribing") setPhase("listening");
      }),
      error: (message) => fail(run, message),
      done: () => end(run),
    };
    try {
      run.ctl = cfg.dictation(io);
    } catch (e) {
      fail(run, errText(e));
    }
  }

  // ---------- talk ----------

  async function talk(t) {
    let o;
    try { o = t.build(); } catch (e) { report(errText(e), t.key, "talk"); return; }
    const run = begin("talk", t);
    let session = null;
    // Tachy's own ears and voice rest while this one talks, and its agent
    // answers ask_tachy only then (`tachy_talk`).
    const rest = (on) => { if (cfg.rest) cfg.invoke("tachy_talk", { on }).catch(() => {}); };
    run.hard = () => { session?.stop(); rest(false); };
    rest(true);
    try {
      session = await window.Realtime.start({
        invoke: cfg.invoke,
        instructions: o.instructions,
        tools: o.tools || [],
        call: o.call,
        on: (ev) => {
          if (cur === run) {
            if (ev.kind === "level") bars(Math.max(ev.you, ev.them));
            else if (ev.kind === "state") setPhase(ev.phase);
            else if (ev.kind === "speaking") { if (ev.on) setPhase("speaking"); }
            else if (ev.kind === "error") report(ev.message, t.key, "talk");
            else if (ev.kind === "closed" && end(run)) run.hard();
          }
          if (ev.kind !== "level" && o.on) o.on(ev);
        },
      });
    } catch (e) {
      fail(run, errText(e));
      return;
    }
    // Ended with a tap while it was still connecting: the call that came up goes too.
    if (cur === run && session) return;
    session?.stop();
    if (end(run)) rest(false);
  }

  // ---------- the user's side ----------

  // A tap ends the session at once; for dictation the last phrase is given a
  // moment to arrive first (a second tap does not wait).
  function stop() {
    const run = cur;
    if (!run) return;
    if (run.mode === "dictate" && S.phase !== "stopping") {
      setPhase("stopping");
      timers.stop = setTimeout(() => { if (end(run)) run.hard(); }, STOP_GRACE_MS);
      if (run.ctl) run.ctl.stop(false);
      return;
    }
    if (end(run)) run.hard();
  }

  function bindMic(t) {
    let press = null;
    const b = t.mic;
    b.addEventListener("pointerdown", (e) => {
      if (e.button !== 0 || b.disabled) return;
      try { b.setPointerCapture(e.pointerId); } catch { /* a synthetic pointer */ }
      press = { at: performance.now(), started: !cur };
      if (press.started) dictate(t);
    });
    // Held: push to talk, released ends it. Tapped: it keeps listening until tapped again.
    const release = () => {
      if (press && press.started && performance.now() - press.at >= HOLD_MS && cur && cur.t === t) stop();
    };
    b.addEventListener("pointerup", release);
    b.addEventListener("pointercancel", release);
    b.addEventListener("contextmenu", (e) => e.preventDefault());
    b.addEventListener("click", () => {
      const p = press;
      press = null;
      if (p && p.started) return; // the press began it
      if (!cur) dictate(t);
      else if (cur.t === t && cur.mode === "dictate") stop();
    });
  }

  const canTalk = () => !!cfg.invoke && !!window.Realtime && cfg.surface !== "";

  // ---------- the surface's side ----------

  window.Voice = {
    /* `surface`: "desktop", "phone" or "tachy"; `toast(message)` shows an error. */
    init({ surface, toast }) {
      const tauri = window.__TAURI__ && window.__TAURI__.core;
      cfg.surface = surface;
      cfg.toast = toast;
      cfg.invoke = tauri ? tauri.invoke : null;
      cfg.Channel = tauri ? tauri.Channel : null;
      cfg.rest = !!tauri && surface !== "phone";
      cfg.dictation = surface === "desktop" && tauri ? streamed
        : surface === "phone" ? (tauri ? phrase : window.SpeechRecognition || window.webkitSpeechRecognition ? browser : null)
        : null;
    },

    attach(target, { key, talk: options }) {
      const t = { key, ta: target.ta, mic: target.mic, talk: target.talk, setText: target.setText && ((v) => target.setText(v)), build: options, held: null };
      for (let i = targets.length - 1; i >= 0; i--) if (!targets[i].ta.isConnected) targets.splice(i, 1);
      targets.push(t);
      if (t.mic) bindMic(t);
      if (t.talk) t.talk.addEventListener("click", () => { if (cur && cur.t === t && cur.mode === "talk") stop(); else if (!cur) talk(t); });
      paint();
    },

    /* Whether OpenAI talk is set up: from a `cloud_state` the page already
       has, or asked for here. */
    async refresh(state) {
      if (!canTalk()) return;
      try { state = state || (await cfg.invoke("cloud_state")); S.ready = !!(state.talk && state.talk.ready); } catch { S.ready = false; }
      paint();
    },

    // Whether a talk session runs, on the input `key` when given.
    talking: (key) => !!cur && cur.mode === "talk" && (key === undefined || cur.t.key === key),
    // `{ phase, mode, key, error }`; phase is "error" while a failure is shown.
    get state() {
      return cur ? { phase: S.phase, mode: cur.mode, key: cur.t.key, error: "" } : { phase: S.error ? "error" : "idle", mode: "", key: "", error: S.error };
    },
    subscribe(f) { subs.add(f); return () => subs.delete(f); },
    stop,
  };
})();
