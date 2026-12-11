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

  window.chatCore = { esc, render, splitThink, chatStream };
})();
