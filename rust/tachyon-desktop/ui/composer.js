"use strict";

/* The message box of every conversation, on the window's Chat and Agent pages
   and the phone's: one rounded card with the text, then a row with the model
   pill, the microphone and talk buttons and the send button, which becomes
   stop while the reply runs. The pill opens a popover with the choices of
   the conversation (model, thinking, and the less common ones). Everything
   that appears later (the pill, the buttons) has its place in the row
   already, so nothing moves when it does. Needs chat-core.js for esc. */
(() => {
  const { esc } = window.chatCore;

  const SEND = '<svg class="i-send" viewBox="0 0 20 20" aria-hidden="true"><path d="M10 16V4.5M5 9.2l5-5 5 5"/></svg>';
  const STOP = '<svg class="i-stop" viewBox="0 0 20 20" aria-hidden="true"><rect x="5.5" y="5.5" width="9" height="9" rx="2"/></svg>';
  const CHEV = '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="m6 8 4 4 4-4"/></svg>';
  const MIC = '<svg viewBox="0 0 20 20" aria-hidden="true"><rect x="7.5" y="2.5" width="5" height="9.5" rx="2.5"/><path d="M4.5 9.5a5.5 5.5 0 0 0 11 0M10 15v2.5"/></svg>';
  const WAVE = '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M3 8.5v3"/><path d="M6.5 6v8"/><path d="M10 3.5v13"/><path d="M13.5 6v8"/><path d="M17 8.5v3"/></svg>';

  /* o: { id, placeholder, enter, hint, mic, talk }: mic and talk (booleans) add the
     two buttons; ui/voice.js shows them and hides what the surface cannot do. */
  function html(o = {}) {
    const id = o.id;
    return `<form class="composer" id="${id}-form" autocomplete="off">
      <div class="pop up" hidden></div>
      <div class="composer-box">
        <textarea id="${id}-text" rows="1" placeholder="${esc(o.placeholder || "")}" spellcheck="false" autocapitalize="sentences" enterkeyhint="${o.enter === "send" ? "send" : "enter"}"></textarea>
        <div class="composer-row">
          <button type="button" class="pill" id="${id}-pill" aria-haspopup="true" aria-expanded="false" hidden><span class="pill-text"></span>${CHEV}</button>
          <span class="spacer"></span>
          ${o.mic ? `<button type="button" class="ci mic" id="${id}-mic" aria-label="Dictate" aria-pressed="false">${MIC}</button>` : ""}
          ${o.talk ? `<button type="button" class="ci talk-btn" id="${id}-talk" aria-label="Talk by voice" hidden>${WAVE}</button>` : ""}
          <button type="submit" class="send" id="${id}-go" aria-label="Send">${SEND}${STOP}</button>
        </div>
      </div>
      ${o.hint ? `<div class="composer-hint" id="${id}-hint"></div>` : ""}
    </form>`;
  }

  /* ---------- popover: groups of choices and fields ----------
     { id, name, options: [{ value, name }], value, layout: "list" | "row" }
     { id, name, type: "number", value, placeholder, step, min, max }
     { id, name, type: "check", value, text }
     { id, type: "action", text, danger }
     { type: "note", text } */
  function groupHtml(g) {
    if (g.type === "action") return `<button type="button" class="pop-action${g.danger ? " danger" : ""}" data-opt="${esc(g.id)}">${esc(g.text)}</button>`;
    if (g.type === "note") return `<p class="pop-note">${esc(g.text)}</p>`;
    if (g.type === "number") return `<label class="pop-group"><span class="label">${esc(g.name)}</span><input type="number" inputmode="decimal" data-opt="${esc(g.id)}" placeholder="${esc(g.placeholder || "")}" step="${g.step || 1}"${g.min != null ? ` min="${g.min}"` : ""}${g.max != null ? ` max="${g.max}"` : ""}></label>`;
    if (g.type === "check") return `<label class="pop-group pop-check"><input type="checkbox" data-opt="${esc(g.id)}"><span>${esc(g.text || g.name)}</span></label>`;
    return `<div class="pop-group${g.layout === "list" ? " list" : ""}" role="group" aria-label="${esc(g.name)}"><span class="label">${esc(g.name)}</span><div class="pop-choices">${g.options.map((v) => `<button type="button" class="pop-choice" data-opt="${esc(g.id)}" data-val="${esc(v.value)}" aria-pressed="false">${esc(v.name)}</button>`).join("")}</div></div>`;
  }

  /* The popover's structure is rebuilt only when it changed; values are
     written in place, so a field being typed in keeps its focus. */
  function fill(el, groups) {
    const h = groups.map(groupHtml).join("");
    if (el.dataset.s !== h) { el.innerHTML = h; el.dataset.s = h; }
    for (const g of groups) {
      if (!g.id) continue;
      if (g.type === "number" || g.type === "check") {
        const i = el.querySelector(`[data-opt="${CSS.escape(g.id)}"]`);
        if (!i || document.activeElement === i) continue;
        if (g.type === "check") i.checked = !!g.value;
        else i.value = g.value ?? "";
      } else {
        for (const b of el.querySelectorAll(`.pop-choice[data-opt="${CSS.escape(g.id)}"]`)) b.setAttribute("aria-pressed", String(b.dataset.val === String(g.value ?? "")));
      }
    }
  }

  /* A popover on `el`: `onOpt(id, value)` for a tap on a choice and for a
     changed field. Says what the tap did before the owner repaints. With
     `inline` the element is not a popover but a place for the same groups
     (a sheet): it is never closed by a tap outside. */
  function pop(el, onOpt, anchors = [], inline = false) {
    const p = {
      el,
      groups: [],
      get open() { return !el.hidden; },
      set(groups) { p.groups = groups; if (p.open) fill(el, groups); },
      show(on) {
        if (on === p.open) return;
        if (on) fill(el, p.groups);
        el.hidden = !on;
        for (const a of anchors) a.setAttribute("aria-expanded", String(on));
      },
    };
    el.addEventListener("click", (e) => {
      const a = e.target.closest(".pop-action");
      if (a) { onOpt(a.dataset.opt, true); return; }
      const b = e.target.closest(".pop-choice");
      if (!b || b.getAttribute("aria-pressed") === "true") return;
      for (const x of el.querySelectorAll(`.pop-choice[data-opt="${CSS.escape(b.dataset.opt)}"]`)) x.setAttribute("aria-pressed", String(x === b));
      onOpt(b.dataset.opt, b.dataset.val);
    });
    el.addEventListener("change", (e) => {
      const i = e.target.closest("input[data-opt]");
      if (i) onOpt(i.dataset.opt, i.type === "checkbox" ? i.checked : i.value);
    });
    if (inline) return p;
    document.addEventListener("click", (e) => {
      if (!p.open) return;
      const path = e.composedPath();
      if (path.includes(el) || anchors.some((a) => path.includes(a))) return;
      p.show(false);
    });
    document.addEventListener("keydown", (e) => { if (e.key === "Escape" && p.open) p.show(false); });
    return p;
  }

  /* o: { enter: "send" | "newline", maxHeight(), onSend(text), onStop(),
          onOpt(id, value), onPill(c), voice: { key, talk() } } (voice: what
          `Voice.attach` takes, to run dictation and talk from the buttons) */
  function mount(form, o) {
    const q = (s) => form.querySelector(s);
    const ta = q("textarea");
    const pillEl = q(".pill");
    const c = {
      form,
      ta,
      pill: pillEl,
      send: q(".send"),
      hintEl: q(".composer-hint"),
      mic: q(".mic"),
      talk: q(".talk-btn"),
      busy: false,
      // The height of the text: its content and its own borders, no more (a
      // bare scrollHeight is short by the border and leaves the first line scrolling).
      grow() {
        const max = o.maxHeight ? o.maxHeight() : 200;
        ta.style.height = "auto";
        const h = ta.scrollHeight + (ta.offsetHeight - ta.clientHeight);
        ta.style.height = `${Math.min(max, h)}px`;
        ta.style.overflowY = h > max ? "auto" : "hidden";
      },
      setBusy(on) {
        if (on === c.busy) return;
        c.busy = on;
        form.classList.toggle("busy", on);
        c.send.setAttribute("aria-label", on ? "Stop" : "Send");
      },
      setPill(text, hidden) {
        pillEl.hidden = !!hidden;
        const t = q(".pill-text");
        if (t.textContent !== text) t.textContent = text;
      },
      setHint(text) {
        if (c.hintEl && c.hintEl.textContent !== text) c.hintEl.textContent = text;
      },
      setText(v) { ta.value = v; c.grow(); },
      focus() { ta.focus(); },
    };
    c.pop = pop(q(".pop"), (id, v) => o.onOpt && o.onOpt(id, v), [pillEl]);
    c.setPop = c.pop.set;
    ta.addEventListener("input", c.grow);
    ta.addEventListener("keydown", (e) => {
      if (e.key !== "Enter" || e.isComposing) return;
      const send = o.enter === "send" ? !e.shiftKey : e.ctrlKey || e.metaKey;
      if (!send) return;
      e.preventDefault();
      form.requestSubmit();
    });
    form.addEventListener("submit", (e) => {
      e.preventDefault();
      if (c.busy) { o.onStop && o.onStop(); return; }
      const text = ta.value.trim();
      if (!text) return;
      c.setText("");
      o.onSend(text);
    });
    pillEl.addEventListener("click", () => (o.onPill ? o.onPill(c) : c.pop.show(!c.pop.open)));
    if (o.voice) window.Voice.attach(c, o.voice);
    return c;
  }

  window.Composer = { html, mount, pop, fill };
})();
