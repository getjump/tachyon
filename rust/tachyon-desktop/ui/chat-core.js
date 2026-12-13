"use strict";

/* Shared by the chat page and the quick prompt: streaming through the app
   and a small Markdown renderer (paragraphs, lists, headings, code). */
(() => {
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

  function inline(raw) {
    return raw
      .split(/(`[^`\n]+`)/)
      .map((part, i) => {
        if (i % 2) return `<code>${esc(part.slice(1, -1))}</code>`;
        return esc(part)
          .replace(/\*\*([^*\n]+)\*\*/g, "<b>$1</b>")
          .replace(/(^|[^*\w])\*([^*\n]+)\*(?![*\w])/g, "$1<i>$2</i>");
      })
      .join("");
  }

  function render(src) {
    const lines = String(src ?? "").replace(/\r/g, "").split("\n");
    const out = [];
    let para = [];
    let list = null;
    const flushPara = () => {
      if (para.length) out.push(`<p>${para.map(inline).join("<br>")}</p>`);
      para = [];
    };
    const flushList = () => {
      if (list) out.push(`<${list.tag}>${list.items.map((i) => `<li>${inline(i)}</li>`).join("")}</${list.tag}>`);
      list = null;
    };
    for (let i = 0; i < lines.length; i++) {
      const l = lines[i];
      const fence = l.match(/^\s*```\s*([\w+-]*)/);
      if (fence) {
        flushPara();
        flushList();
        const code = [];
        i++;
        while (i < lines.length && !/^\s*```\s*$/.test(lines[i])) code.push(lines[i++]);
        out.push(`<div class="md-code"><div class="md-code-head"><span>${esc(fence[1] || "code")}</span><button class="btn ghost" data-act="copy-code">Copy</button></div><pre class="selectable">${esc(code.join("\n"))}</pre></div>`);
        continue;
      }
      const h = l.match(/^(#{1,4})\s+(.*)/);
      if (h) {
        flushPara();
        flushList();
        out.push(`<h4>${inline(h[2])}</h4>`);
        continue;
      }
      const li = l.match(/^\s*([-*+]|\d+[.)])\s+(.*)/);
      if (li) {
        flushPara();
        const tag = /\d/.test(li[1]) ? "ol" : "ul";
        if (!list || list.tag !== tag) {
          flushList();
          list = { tag, items: [] };
        }
        list.items.push(li[2]);
        continue;
      }
      if (!l.trim()) {
        flushPara();
        flushList();
        continue;
      }
      if (list && /^\s{2,}\S/.test(l)) {
        list.items[list.items.length - 1] += ` ${l.trim()}`;
        continue;
      }
      flushList();
      para.push(l);
    }
    flushPara();
    flushList();
    return out.join("");
  }

  /* Reasoning that arrives inline, inside think tags, comes apart from the
     answer. A template that opens the tag in the prompt sends only the
     closing one. */
  function splitThink(text) {
    const t = String(text ?? "");
    const m = t.match(/^\s*<think>([\s\S]*?)(<\/think>|$)/);
    if (m) return { think: m[1].trim(), answer: t.slice(m[0].length).replace(/^\s+/, ""), open: m[2] === "" };
    const j = t.indexOf("</think>");
    if (j >= 0) return { think: t.slice(0, j).trim(), answer: t.slice(j + 8).replace(/^\s+/, ""), open: false };
    return { think: "", answer: t, open: false };
  }

  function chatStream(req, onEvent) {
    const ch = new window.__TAURI__.core.Channel();
    ch.onmessage = onEvent;
    return window.__TAURI__.core.invoke("chat_send", { req, onEvent: ch });
  }

  /* ---------- DOM reconciliation ----------
     Nodes keep their identity, so a selection, a scroll position, a hover or
     a fold the reader opened survive a repaint. Elements are matched by
     data-key (moved, not replaced); nodes without one by position. The open
     state of a <details> is the reader's: it is written on a node that exists
     only when the open state the data wants (data-open) has changed, as when
     a reply's reasoning ends and its fold closes. */
  const tpl = document.createElement("template");

  function patchEl(x, y) {
    if (x.tagName === "DETAILS") {
      const want = y.getAttribute("data-open");
      if (want !== null && want !== x.getAttribute("data-open")) x.open = y.hasAttribute("open");
    }
    for (const at of [...x.attributes]) if (!y.hasAttribute(at.name) && !(at.name === "open" && x.tagName === "DETAILS")) x.removeAttribute(at.name);
    for (const at of y.attributes) if (x.getAttribute(at.name) !== at.value && !(at.name === "open" && x.tagName === "DETAILS")) x.setAttribute(at.name, at.value);
    morphChildren(x, y);
  }

  function morphChildren(a, b) {
    let byKey = null;
    for (let n = a.firstChild; n; n = n.nextSibling) {
      const k = n.nodeType === 1 ? n.getAttribute("data-key") : null;
      if (k != null) (byKey ||= new Map()).set(k, n);
    }
    let cur = a.firstChild;
    while (b.firstChild) {
      const y = b.firstChild;
      const k = y.nodeType === 1 ? y.getAttribute("data-key") : null;
      let x = null;
      if (k != null) {
        x = byKey && byKey.get(k);
        if (x) byKey.delete(k);
      } else if (cur && cur.nodeType === y.nodeType && cur.nodeName === y.nodeName && !(cur.nodeType === 1 && cur.hasAttribute("data-key"))) x = cur;
      if (!x) { a.insertBefore(y, cur); continue; }
      if (x === cur) cur = cur.nextSibling;
      else if (k != null) a.insertBefore(x, cur);
      if (x.nodeType === 1) patchEl(x, y);
      else if (x.nodeValue !== y.nodeValue) x.nodeValue = y.nodeValue;
      b.removeChild(y);
    }
    while (cur) { const next = cur.nextSibling; a.removeChild(cur); cur = next; }
    if (byKey) for (const n of byKey.values()) if (n.parentNode === a) a.removeChild(n);
  }

  function morph(el, html) {
    tpl.innerHTML = html;
    morphChildren(el, tpl.content);
  }

  /* A list of keyed items with one root element each, as the messages of a
     conversation: an item is built again only when its sig changed, so a
     streaming reply touches its own node and nothing else. `items` are
     { key, sig, html() }. */
  let gen = 0;
  function syncList(host, items) {
    const have = new Map();
    for (let n = host.firstElementChild; n; n = n.nextElementSibling) if (n._sig !== undefined) have.set(n.getAttribute("data-key"), n);
    const mark = ++gen;
    let cur = host.firstElementChild;
    for (const it of items) {
      let el = have.get(it.key);
      if (el) {
        have.delete(it.key);
        if (el._sig !== it.sig) {
          tpl.innerHTML = it.html();
          patchEl(el, tpl.content.firstElementChild);
          el._sig = it.sig;
        }
        if (el === cur) cur = cur.nextElementSibling;
        else host.insertBefore(el, cur);
      } else {
        tpl.innerHTML = it.html();
        el = tpl.content.firstElementChild;
        el._sig = it.sig;
        host.insertBefore(el, cur);
      }
      el._gen = mark;
    }
    // What is not an item any more: replies that went, a state's placeholder, stray text.
    for (let n = host.firstChild; n;) {
      const next = n.nextSibling;
      if (n._gen !== mark) host.removeChild(n);
      n = next;
    }
  }

  /* ---------- messages ---------- */
  const keys = new WeakMap();
  let seq = 0;
  /* A message's identity in the DOM, whatever its place in the list. */
  const keyOf = (m) => { let k = keys.get(m); if (!k) keys.set(m, (k = ++seq)); return k; };

  /* Text from the model into a message, with the time its reasoning took. */
  function delta(m, content = "", reasoning = "") {
    const now = Date.now();
    m.content += content;
    m.reasoning += reasoning;
    if (m.thinkDone) return;
    const sp = splitThink(m.content);
    if (!m.thinkAt && (m.reasoning || sp.think || sp.open)) m.thinkAt = now;
    if (m.thinkAt && sp.answer) { m.thinkMs = now - m.thinkAt; m.thinkDone = true; }
  }

  const COPY = '<svg viewBox="0 0 16 16" aria-hidden="true"><rect x="5" y="5" width="8.5" height="8.5" rx="1.5"/><path d="M10.5 5V3.5A1.5 1.5 0 0 0 9 2H3.5A1.5 1.5 0 0 0 2 3.5V9a1.5 1.5 0 0 0 1.5 1.5H5"/></svg>';
  const AGAIN = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M13 8a5 5 0 1 1-1.6-3.7M13 2.5v3h-3"/></svg>';

  function statsText(s) {
    return [s.tokens != null ? `${s.tokens} tokens` : "", s.tps ? `${s.tps.toFixed(1)} tok/s` : "", s.ttft_ms != null ? `first token ${s.ttft_ms} ms` : ""].filter(Boolean).join(", ");
  }

  function searchText(m) {
    const r = m.search;
    if (!r) return "";
    return [
      `${r.valid}/${r.candidates} answers, ${r.selection}`,
      `${r.requests} requests`,
      `${r.prompt_tokens ?? "?"} input / ${r.completion_tokens ?? "?"} output${r.usage_reports < r.requests ? " (partial)" : ""}`,
      r.cached_tokens == null ? "cache not reported" : `${r.cached_tokens} cached${r.cache_reports < r.requests ? " (partial)" : ""}`,
      r.cache_write_tokens != null ? `${r.cache_write_tokens} written to cache` : "",
      m.stats && m.stats.ms != null ? `${(m.stats.ms / 1000).toFixed(1)} s` : "",
    ].filter(Boolean).join(" / ");
  }

  /* What changes the markup of a message; a message with the same sig is
     left as it is. `o.last` and `o.live` come from the list. */
  function messageSig(m, o) {
    return `${m.role}|${m.content.length}|${(m.reasoning || "").length}|${o.live ? 1 : 0}|${o.last ? 1 : 0}|${m.error || ""}|${m.status || ""}|${m.stats ? 1 : 0}|${m.thinkOpen}|${m.thinkMs || 0}|${m.search ? 1 : 0}|${o.i}`;
  }

  /* One message, the same on every surface: the reader's words in a bubble,
     the model's flat, with its reasoning in a fold above and a foot under
     it. The foot is there while the reply streams (hidden), so its arrival
     moves nothing. o: { i, last, live }. */
  function messageHtml(m, o = {}) {
    const key = `m${keyOf(m)}`;
    if (m.role === "user") return `<div class="msg user" data-key="${key}"><div class="bubble selectable">${esc(m.content)}</div></div>`;
    const sp = splitThink(m.content);
    const think = [m.reasoning, sp.think].filter(Boolean).join("\n");
    const live = !!o.live;
    const thinking = live && !sp.answer && !!(think || sp.open);
    const label = thinking ? "Thinking" : m.thinkMs >= 1000 ? `Thought for ${Math.round(m.thinkMs / 1000)}s` : "Thought";
    const open = m.thinkOpen ?? thinking;
    const fold = think
      ? `<details class="think" data-key="t${keyOf(m)}"${open ? " open" : ""} data-open="${open ? 1 : 0}"><summary>${label}</summary><div class="md selectable">${render(think)}</div></details>`
      : "";
    const answer = sp.answer ? render(sp.answer) : live && !thinking && m.status ? `<p class="wait">${esc(m.status)}</p>` : "";
    const stats = m.stats ? statsText(m.stats) : "";
    const note = searchText(m);
    return `<div class="msg assistant${live ? " live" : ""}${thinking ? " thinking" : ""}${m.error ? " err" : ""}" data-key="${key}">${fold}<div class="md answer selectable">${answer}</div>`
      + (m.error ? `<div class="msg-err selectable">${esc(m.error)}</div>` : "")
      + (note ? `<div class="msg-note selectable">${esc(note)}</div>` : "")
      + `<div class="msg-foot${live ? " wait" : ""}"><span class="msg-stats">${esc(stats)}</span><button type="button" class="btn ghost" data-act="msg-copy" data-i="${o.i}">${COPY}Copy</button>${o.last ? `<button type="button" class="btn ghost" data-act="msg-again">${AGAIN}Regenerate</button>` : ""}</div></div>`;
  }

  /* A conversation with nothing in it yet: a greeting, what the model is,
     and a few things to try (buttons with data-say) or to do (data-act).
     o: { hello, sub, say: [text], actions: [{ act, text, primary }] } */
  function emptyHtml(o) {
    const chips = [...(o.actions || []).map((a) => `<button type="button" class="chip-btn${a.primary ? " primary" : ""}" data-act="${esc(a.act)}">${esc(a.text)}</button>`), ...(o.say || []).map((t) => `<button type="button" class="chip-btn" data-say="${esc(t)}">${esc(t)}</button>`)];
    return `<div class="chat-empty" data-key="empty"><div class="hello">${esc(o.hello)}</div><div class="sub">${esc(o.sub)}</div>${chips.length ? `<div class="suggest">${chips.join("")}</div>` : ""}</div>`;
  }

  /* The messages of a conversation into its log. `live`: the last message is
     still being written. */
  function paintMessages(host, msgs, live) {
    syncList(host, msgs.map((m, i) => {
      const o = { i, last: i === msgs.length - 1, live: live && i === msgs.length - 1 };
      return { key: `m${keyOf(m)}`, sig: messageSig(m, o), html: () => messageHtml(m, o) };
    }));
  }

  /* The reader's own fold of a reasoning block: kept in the message, for
     when the node is built again. `byKey(k)` finds the message of "t<id>". */
  function wireFolds(root, byKey) {
    root.addEventListener("click", (e) => {
      const d = e.target.closest("summary")?.parentElement;
      if (!d || d.tagName !== "DETAILS" || !d.classList.contains("think")) return;
      const m = byKey(Number(d.getAttribute("data-key").slice(1)));
      if (m) m.thinkOpen = !d.open;
    }, true);
  }
  const messageByKey = (msgs) => (k) => msgs().find((m) => keyOf(m) === k);

  /* ---------- scrolling ----------
     A log stays on its last line while the reader is there, and lets go the
     moment they scroll up. `pinned` follows the scroll position, not the
     geometry at the time of a repaint, so a taller composer or a longer
     reply cannot unpin it. */
  function follow(log, slack = 48) {
    const f = {
      pinned: true,
      stick() { f.pinned = true; f.after(); },
      after() {
        const end = log.scrollHeight - log.clientHeight;
        if (f.pinned && end - log.scrollTop > 0.5) log.scrollTop = end;
      },
      // For a chat that was left and is opened again.
      save() { return { top: log.scrollTop, pinned: f.pinned }; },
      restore(s) {
        if (!s || s.pinned) return f.stick();
        f.pinned = false;
        log.scrollTop = s.top;
      },
    };
    log.addEventListener("scroll", () => { f.pinned = log.scrollHeight - log.scrollTop - log.clientHeight < slack; }, { passive: true });
    if (window.ResizeObserver) new ResizeObserver(() => f.after()).observe(log);
    return f;
  }

  window.chatCore = { esc, render, splitThink, chatStream, morph, syncList, keyOf, delta, messageHtml, emptyHtml, paintMessages, wireFolds, messageByKey, follow, statsText };
})();
