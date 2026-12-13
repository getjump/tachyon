/* A coding agent's session, built from the events of acp_host.rs and
   rendered as HTML: the window's Agent page and the phone page share it.
   It needs chat-core.js for esc, markdown and the keyed list. */
(() => {
  const { esc, render, syncList } = window.chatCore;

  const session = () => ({ items: [], tools: {}, plan: null, usage: null, options: [], commands: [], busy: false, status: "", ended: null, agent: null });

  // Text chunks of one message arrive one by one; join them into the item
  // they continue.
  function chunk(st, type, u) {
    const text = u.content?.type === "text" ? u.content.text : "";
    if (!text) return;
    const last = st.items[st.items.length - 1];
    if (last && last.type === type && (last.mid ?? null) === (u.messageId ?? null)) last.text += text;
    else st.items.push({ type, mid: u.messageId ?? null, text });
  }

  function tool(st, id) {
    if (!st.tools[id]) {
      st.tools[id] = { id, title: "", kind: "other", status: "pending", content: [], locations: [] };
      st.items.push({ type: "tool", id });
    }
    return st.tools[id];
  }

  function apply(st, ev) {
    switch (ev.kind) {
      case "status": st.status = ev.text; break;
      case "note": st.items.push({ type: "note", level: ev.level || "", text: ev.text || "" }); break;
      case "opened":
        st.agent = ev.info?.agent || null;
        st.options = ev.info?.session?.configOptions || [];
        break;
      case "prompt":
        st.items.push({ type: "user", text: ev.text || "" });
        st.busy = true;
        break;
      case "answered":
        for (const t of Object.values(st.tools)) if (t.ask && JSON.stringify(t.ask.id) === JSON.stringify(ev.id)) t.ask = null;
        break;
      case "update": {
        const u = ev.update || {};
        switch (u.sessionUpdate) {
          case "agent_message_chunk": chunk(st, "text", u); break;
          case "agent_thought_chunk": chunk(st, "thought", u); break;
          case "user_message_chunk": chunk(st, "user", u); break;
          case "tool_call":
          case "tool_call_update": {
            const t = tool(st, u.toolCallId);
            for (const k of ["title", "kind", "status", "rawInput"]) if (u[k] != null) t[k] = u[k];
            if (Array.isArray(u.content)) t.content = u.content;
            if (Array.isArray(u.locations) && u.locations.length) t.locations = u.locations;
            if (t.status === "completed" || t.status === "failed") t.ask = null;
            break;
          }
          case "plan": st.plan = u.entries || []; break;
          case "usage_update": st.usage = { used: u.used, size: u.size }; break;
          case "available_commands_update": st.commands = u.availableCommands || []; break;
          case "config_option_update": if (Array.isArray(u.configOptions)) st.options = u.configOptions; break;
          case "current_mode_update": {
            const m = st.options.find((o) => o.category === "mode");
            if (m) m.currentValue = u.currentModeId;
            break;
          }
        }
        break;
      }
      case "permission": {
        const t = tool(st, ev.toolCall?.toolCallId || `ask-${ev.id}`);
        if (!t.title) t.title = ev.toolCall?.title || "Tool";
        if (ev.toolCall?.kind) t.kind = ev.toolCall.kind;
        if (!t.content.length && Array.isArray(ev.toolCall?.content)) t.content = ev.toolCall.content;
        t.ask = { id: ev.id, options: ev.options || [] };
        break;
      }
      case "turn":
        st.busy = false;
        st.status = "";
        // A turn that was stopped can leave tools without a last update.
        for (const t of Object.values(st.tools)) {
          t.ask = null;
          if (t.status === "pending" || t.status === "in_progress") t.status = "stopped";
        }
        if (ev.error) st.items.push({ type: "note", level: "err", text: ev.error });
        else if (ev.stopReason && ev.stopReason !== "end_turn") st.items.push({ type: "note", level: "", text: STOPS[ev.stopReason] || `Stopped: ${ev.stopReason}` });
        if (ev.at || ev.ms != null || ev.usage) st.items.push({ type: "meta", at: ev.at, ms: ev.ms, usage: ev.usage });
        break;
      case "exit":
        st.busy = false;
        st.ended = { code: ev.code, stderr: ev.stderr || "" };
        break;
    }
  }

  const STOPS = { cancelled: "Stopped.", max_tokens: "The answer hit the token limit.", max_turn_requests: "The agent hit its limit of model calls for one message.", refusal: "The model declined." };

  const CLOSED = "That agent session is closed.";

  /* Reads a session's events until it ends or `stop()` says so. `read(after)`
     asks for the events numbered `after` and up (acp_events, or GET
     /agent/events), waiting a while for one; `changed()` repaints. A
     failed read is retried: a phone's connection comes and goes. */
  async function follow(st, read, changed, stop = () => false) {
    let after = 0, fails = 0;
    while (!stop()) {
      let r;
      try {
        r = await read(after);
        fails = 0;
      } catch (e) {
        const text = typeof e === "string" ? e : e?.message || String(e);
        if (text.includes(CLOSED)) {
          st.busy = false;
          for (const t of Object.values(st.tools)) t.ask = null;
          if (!st.ended) st.ended = { code: null, stderr: "", closed: true };
          changed();
          return;
        }
        st.offline = text;
        changed();
        fails += 1;
        await new Promise((ok) => setTimeout(ok, Math.min(10000, 500 * 2 ** Math.min(fails, 5))));
        continue;
      }
      if (stop()) return;
      st.offline = "";
      if (r.gap) st.items.push({ type: "note", level: "", text: "Earlier events of this session were dropped." });
      for (const ev of r.events || []) apply(st, ev);
      after = r.next;
      st.busy = !!r.busy && !r.ended;
      changed();
      if (r.ended && !(r.events || []).length) return;
    }
  }

  /* ---------- rendering ---------- */
  const SVG = (p) => `<svg viewBox="0 0 16 16" aria-hidden="true">${p}</svg>`;
  const KIND = {
    read: SVG('<path d="M3 2.5h6.5L13 6v7.5H3z M9.5 2.5V6H13"/>'),
    edit: SVG('<path d="M10.5 2.5l3 3-7.5 7.5H3v-3z"/>'),
    delete: SVG('<path d="M3.5 4.5h9M6 4.5V3h4v1.5M4.5 4.5l.7 9h5.6l.7-9"/>'),
    move: SVG('<path d="M2.5 8h10M9.5 5l3 3-3 3"/>'),
    search: SVG('<circle cx="7" cy="7" r="4"/><path d="M10 10l3.5 3.5"/>'),
    execute: SVG('<path d="m3.5 5 3 3-3 3M8.5 11h4"/>'),
    think: SVG('<path d="M4 6.5a4 4 0 1 1 6.5 3.1V12h-4V9.6A4 4 0 0 1 4 6.5zM6.5 14h3"/>'),
    fetch: SVG('<circle cx="8" cy="8" r="5.5"/><path d="M2.5 8h11M8 2.5c2 2.2 2 8.8 0 11M8 2.5c-2 2.2-2 8.8 0 11"/>'),
    other: SVG('<path d="M6 3.5 3.5 6l3 3M10 7l3 3-2.5 2.5M9.5 3l-3 10"/>'),
  };
  const STATE = { pending: "Waiting", in_progress: "Running", completed: "Done", failed: "Failed", stopped: "Stopped" };

  // A line diff: common ends kept apart, the middle by LCS when small enough.
  function lineDiff(a, b) {
    const A = (a || "").replace(/\n$/, "").split("\n"), B = (b || "").replace(/\n$/, "").split("\n");
    if (!a) A.length = 0;
    let p = 0;
    while (p < A.length && p < B.length && A[p] === B[p]) p++;
    let s = 0;
    while (s < A.length - p && s < B.length - p && A[A.length - 1 - s] === B[B.length - 1 - s]) s++;
    const a2 = A.slice(p, A.length - s), b2 = B.slice(p, B.length - s);
    let mid = [];
    if (a2.length * b2.length > 250000) mid = a2.map((l) => ["-", l]).concat(b2.map((l) => ["+", l]));
    else {
      const n = a2.length, m = b2.length, L = Array.from({ length: n + 1 }, () => new Uint32Array(m + 1));
      for (let i = n - 1; i >= 0; i--) for (let j = m - 1; j >= 0; j--) L[i][j] = a2[i] === b2[j] ? L[i + 1][j + 1] + 1 : Math.max(L[i + 1][j], L[i][j + 1]);
      let i = 0, j = 0;
      while (i < n && j < m) {
        if (a2[i] === b2[j]) { mid.push([" ", a2[i]]); i++; j++; } else if (L[i + 1][j] >= L[i][j + 1]) mid.push(["-", a2[i++]]); else mid.push(["+", b2[j++]]);
      }
      while (i < n) mid.push(["-", a2[i++]]);
      while (j < m) mid.push(["+", b2[j++]]);
    }
    const ops = A.slice(0, p).map((l) => [" ", l]).concat(mid, A.slice(A.length - s).map((l) => [" ", l]));
    // Number the lines, then keep three lines of context around changes.
    let o = 1, nn = 1;
    const rows = ops.map(([op, text]) => {
      const r = { op, text, o: op === "+" ? "" : o, n: op === "-" ? "" : nn };
      if (op !== "+") o++;
      if (op !== "-") nn++;
      return r;
    });
    const keep = rows.map(() => false);
    rows.forEach((r, i) => { if (r.op !== " ") for (let k = Math.max(0, i - 3); k <= Math.min(rows.length - 1, i + 3); k++) keep[k] = true; });
    const out = [];
    let gap = false;
    rows.forEach((r, i) => {
      if (keep[i]) { out.push(r); gap = false; } else if (!gap) { out.push({ op: "gap" }); gap = true; }
    });
    const added = rows.filter((r) => r.op === "+").length, removed = rows.filter((r) => r.op === "-").length;
    return { rows: out, added, removed };
  }

  // A diff of a long file is the costliest thing a repaint can ask for: it is
  // built once per change of the content, not once per event of the session.
  function diffHtml(c, cwd) {
    const m = c._diff;
    if (m && m.o === c.oldText && m.n === c.newText && m.cwd === cwd) return m.html;
    const d = lineDiff(c.oldText, c.newText);
    const body = d.rows.slice(0, 400).map((r) => r.op === "gap"
      ? `<div class="dl gap"><span></span><span></span><code>...</code></div>`
      : `<div class="dl ${r.op === "+" ? "add" : r.op === "-" ? "del" : ""}"><span>${r.o}</span><span>${r.n}</span><code>${esc(r.text) || " "}</code></div>`).join("");
    const html = `<div class="diff"><div class="diff-head"><span class="mono">${esc(rel(c.path, cwd))}</span><span class="add">+${d.added}</span><span class="del">-${d.removed}</span></div><div class="diff-body">${body}${d.rows.length > 400 ? `<div class="dl gap"><span></span><span></span><code>${d.rows.length - 400} more lines</code></div>` : ""}</div></div>`;
    c._diff = { o: c.oldText, n: c.newText, cwd, html };
    return html;
  }

  const rel = (p, cwd) => (p && cwd && p.startsWith(cwd + "/") ? p.slice(cwd.length + 1) : p || "");
  const clip = (t, n = 4000) => (t.length > n ? `${t.slice(0, n)}\n... ${t.length - n} more characters` : t);

  function buildTool(t, cwd) {
    const texts = [];
    let diffs = "";
    const paths = [];
    for (const c of t.content || []) {
      if (c.type === "diff") { diffs += diffHtml(c, cwd); paths.push(c.path); }
    }
    // A diff says what an edit did; the tool's own summary of it repeats it.
    for (const c of diffs ? [] : t.content || []) {
      if (c.type === "content" && c.content?.type === "text") {
        const x = c.content.text;
        if (x.trim() && !texts.some((y) => y.trim() === x.trim())) texts.push(x);
      }
    }
    const locs = (t.locations || []).filter((l) => !paths.includes(l.path));
    const loc = locs.length ? `<div class="tool-loc mono">${locs.map((l) => esc(rel(l.path, cwd)) + (l.line ? `:${l.line}` : "")).join(", ")}</div>` : "";
    const out = texts.length ? `<pre class="tool-out selectable">${esc(clip(texts.join("\n")))}</pre>` : "";
    const body = diffs + out + loc;
    const state = t.ask ? "Needs your OK" : STATE[t.status] || t.status;
    let title = t.title || t.kind;
    if (paths.length && !paths.some((p) => title.includes(rel(p, cwd)))) title += `: ${paths.map((p) => rel(p, cwd)).join(", ")}`;
    const ask = t.ask ? `<div class="tool-ask">${t.ask.options.map((o) => `<button class="btn ${o.kind === "allow_once" ? "primary" : o.kind?.startsWith("reject") ? "ghost" : ""}" data-act="acp-answer" data-ask="${esc(JSON.stringify(t.ask.id))}" data-opt="${esc(o.optionId)}">${esc(o.name)}</button>`).join("")}</div>` : "";
    const open = t.open ?? (t.ask || t.status === "failed" || (diffs && t.status !== "pending"));
    return `<div class="tool ${esc(t.status)}${t.ask ? " asking" : ""}" data-key="tool-${esc(t.id)}">
      <details ${open ? "open" : ""} data-open="${open ? 1 : 0}" data-key="td-${esc(t.id)}"><summary>
        <span class="tool-icon">${KIND[t.kind] || KIND.other}</span>
        <span class="tool-title">${esc(title)}</span>
        <span class="tool-state">${t.status === "in_progress" && !t.ask ? `<span class="spin"></span>` : ""}${esc(state)}</span>
      </summary>${body || `<div class="tool-out faint">No output.</div>`}</details>${ask}</div>`;
  }

  /* A tool card is built again only when something it shows changed; `v`
     counts the builds and stands for the card in the list's signature. */
  function toolCard(t, cwd) {
    const m = t._card;
    if (m && m.content === t.content && m.locations === t.locations && m.status === t.status && m.ask === t.ask && m.title === t.title && m.kind === t.kind) return m;
    const next = { content: t.content, locations: t.locations, status: t.status, ask: t.ask, title: t.title, kind: t.kind, v: (m ? m.v : 0) + 1, html: "" };
    t._card = next;
    return next;
  }
  function toolHtml(t, cwd) {
    const m = toolCard(t, cwd);
    if (!m.html) m.html = buildTool(t, cwd);
    return m.html;
  }

  function planHtml(st) {
    const plan = st.plan;
    const done = plan.filter((e) => e.status === "completed").length;
    const mark = { completed: "done", in_progress: "now", pending: "" };
    return `<details class="plan"${st.planOpen === false ? "" : " open"} data-open="${st.planOpen === false ? 0 : 1}" data-key="plan"><summary>Plan <span class="faint">${done}/${plan.length}</span></summary><ol>${plan.map((e, i) => `<li class="${mark[e.status] || ""}" data-key="pl${i}">${esc(e.content)}</li>`).join("")}</ol></details>`;
  }

  /* The transcript as keyed items (the plan first), for chatCore.syncList:
     what did not change since the last repaint is not rendered again. */
  function items(st, cwd) {
    const out = [];
    if (st.plan?.length) {
      if (st._plan !== st.plan) { st._plan = st.plan; st._planV = (st._planV || 0) + 1; }
      out.push({ key: "plan", sig: `${st._planV}`, html: () => planHtml(st) });
    }
    const n = st.items.length;
    st.items.forEach((it, i) => {
      const key = `i${i}`;
      if (it.type === "user") out.push({ key, sig: `${it.text.length}`, html: () => `<div class="msg user" data-key="${key}"><div class="bubble selectable">${esc(it.text)}</div></div>` });
      else if (it.type === "text") {
        if (!it.text.trim()) return;
        const live = st.busy && i === n - 1;
        out.push({ key, sig: `${it.text.length}|${live}`, html: () => `<div class="msg assistant${live ? " live" : ""}" data-key="${key}"><div class="md answer selectable">${render(it.text.trim())}</div></div>` });
      } else if (it.type === "thought") {
        if (!it.text.trim()) return;
        const live = st.busy && i === n - 1;
        out.push({ key, sig: `${it.text.length}|${live}`, html: () => `<details class="think msg" data-key="${key}"${it.open ? " open" : ""} data-open="${it.open ? 1 : 0}"><summary>${live ? "Thinking" : "Thought"}</summary><div class="md selectable">${render(it.text.trim())}</div></details>` });
      } else if (it.type === "tool") {
        const t = st.tools[it.id];
        out.push({ key, sig: `${toolCard(t, cwd).v}`, html: () => `<div class="msg" data-key="${key}">${toolHtml(t, cwd)}</div>` });
      } else if (it.type === "note") out.push({ key, sig: "", html: () => `<div class="msg note ${it.level}" data-key="${key}">${esc(it.text)}</div>` });
      else if (it.type === "meta") { const m = metaText(it); if (m) out.push({ key, sig: "", html: () => `<div class="msg meta" data-key="${key}">${esc(m)}</div>` }); }
    });
    const tail = (key, sig, html) => out.push({ key, sig, html });
    if (st.offline) tail("offline", st.offline, () => `<div class="msg note err" data-key="offline">${esc(st.offline)} Trying again.</div>`);
    if (st.busy) { const w = st.status || "Working"; tail("status", w, () => `<div class="msg note" data-key="status"><span class="spin"></span>${esc(w)}</div>`); }
    if (st.ended?.closed) tail("ended", "closed", () => `<div class="msg note" data-key="ended">This session was ended.</div>`);
    else if (st.ended) tail("ended", `${st.ended.code}|${st.ended.stderr}`, () => `<div class="msg note err" data-key="ended">The agent stopped${st.ended.code != null ? ` (exit code ${st.ended.code})` : ""}.${st.ended.stderr ? `<pre class="tool-out selectable">${esc(clip(st.ended.stderr, 2000))}</pre>` : ""}</div>`);
    return out;
  }

  /* The composer's pill and popover for a session's select options: the
     model and how long it thinks, then any other. `extra` is one more entry
     for the model list (a link to the cloud models). */
  function pillText(opts, fallback) {
    const model = opts.find((o) => o.category === "model");
    const think = opts.find((o) => o.category === "thought_level");
    const nameOf = (o) => ((o.options || []).find((v) => v.value === o.currentValue) || {}).name || o.currentValue || "";
    const name = model ? nameOf(model) : (String(fallback || "").match(/\(([^)]+)\)\s*$/) || [null, fallback || ""])[1];
    return [name, think ? `${think.name} ${nameOf(think).toLowerCase()}` : ""].filter(Boolean).join(" · ");
  }
  const groups = (opts, extra) => opts.map((o) => ({
    id: o.id,
    name: o.name,
    layout: o.category === "model" ? "list" : "row",
    value: o.currentValue,
    options: [...(o.options || []).map((v) => ({ value: v.value, name: v.name })), ...(extra && o.id === "model" ? [extra] : [])],
  }));

  /* Paints a session into its log. */
  const paint = (host, st, cwd) => syncList(host, items(st, cwd));

  /* A fold the reader opened or closed stays so, in the session: a repaint
     builds nodes again (or the page is left and opened). */
  function fold(st, key, open) {
    if (key === "plan") st.planOpen = open;
    else if (key.startsWith("td-")) { const t = st.tools[key.slice(3)]; if (t) t.open = open; }
    else if (key.startsWith("i")) { const it = st.items[Number(key.slice(1))]; if (it) it.open = open; }
  }
  /* A click, not the toggle event: repaints toggle too. `current()` gives
     the session on screen. */
  function wireFolds(root, current) {
    root.addEventListener("click", (e) => {
      const d = e.target.closest("summary")?.parentElement;
      const s = d && d.tagName === "DETAILS" && current();
      if (s) fold(s.st, d.getAttribute("data-key") || "", !d.open);
    }, true);
  }

  const kTokens = (n) => (n % 1024 === 0 ? `${n / 1024}K` : n >= 1000 ? `${Math.round(n / 1000)}K` : `${n}`);
  const kCount = (n) => (n >= 1000 ? `${(n / 1000).toFixed(n >= 10000 ? 0 : 1)}K` : `${n}`);
  const took = (ms) => { const s = Math.round(ms / 1000); return s < 60 ? `${s} s` : `${Math.floor(s / 60)} min ${String(s % 60).padStart(2, "0")} s`; };
  /* The line under a turn: when it ended, how long it took, the tokens the
     model read and wrote. */
  function metaText(m) {
    const at = m.at ? new Date(m.at * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }) : "";
    const u = m.usage || {};
    const tok = [u.inputTokens != null ? `in ${kCount(u.inputTokens)}` : "", u.outputTokens != null ? `out ${kCount(u.outputTokens)}` : ""];
    return [at, m.ms != null ? took(m.ms) : "", ...tok].filter(Boolean).join(" · ");
  }
  const usageText = (u) => (u?.size ? `${Math.round((100 * u.used) / u.size)}% of ${kTokens(u.size)} context` : "");

  window.agentCore = { session, apply, follow, items, paint, wireFolds, pillText, groups, lineDiff, usageText, kTokens };
})();
