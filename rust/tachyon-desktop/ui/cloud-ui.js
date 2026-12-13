/* Cloud models with the user's own key (`src/cloud.rs`), the same panel in
   the computer's Preferences and on the phone's Models tab. The page never
   sees a key: it sends one to be saved and gets back only whether it is there. */
(() => {
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
  const SHOWN = 60;

  // `opts`: invoke(cmd, args), say(text, isError), open(url) when the app
  // can open links, changed() after the picked models change.
  function mount(el, opts) {
    const P = { view: null, open: "", list: null, filter: "", busy: "", adding: false };

    async function refresh() {
      try { P.view = await opts.invoke("cloud_state"); } catch (e) { P.view = null; opts.say(String(e), true); }
      paint();
    }

    function picked(p) { return new Set(p.models.map((m) => m.id)); }

    function listHtml(p) {
      if (P.busy === `list:${p.id}`) return `<div class="small muted">Asking ${esc(p.name)} for its models...</div>`;
      if (!P.list || P.list.provider !== p.id) return "";
      const have = picked(p);
      const q = P.filter.trim().toLowerCase();
      const all = P.list.models.filter((m) => !q || m.id.toLowerCase().includes(q) || m.name.toLowerCase().includes(q));
      const rows = all.slice(0, SHOWN).map((m) => `<label class="row small cloud-model">
          <input type="checkbox" data-cloud="toggle" data-id="${esc(m.id)}" data-name="${esc(m.name)}" data-context="${m.context || ""}" data-levels="${esc(JSON.stringify(m.levels ?? null))}" data-vision="${m.vision ?? ""}" ${have.has(m.id) ? "checked" : ""}>
          <span>${esc(m.name)}${m.name !== m.id ? ` <span class="faint mono">${esc(m.id)}</span>` : ""}</span>
          ${m.context ? `<span class="spacer"></span><span class="faint">${Math.round(m.context / 1000)}K</span>` : ""}</label>`).join("");
      const more = all.length > SHOWN ? `<div class="small faint">${all.length - SHOWN} more: narrow the search.</div>` : "";
      return `<div class="stack cloud-list">
          <input type="search" data-cloud="filter" placeholder="Search ${P.list.models.length} models" value="${esc(P.filter)}" autocomplete="off" spellcheck="false">
          ${rows || `<div class="small muted">No model matches.</div>`}${more}
        </div>`;
    }

    // Speech in and out with OpenAI's realtime models: Talk in a chat.
    function talkHtml() {
      const t = P.view.talk;
      const sel = (what, items, cur) => `<select data-cloud="${what}">${items.map(([v, l]) => `<option value="${esc(v)}" ${v === cur ? "selected" : ""}>${esc(l)}</option>`).join("")}</select>`;
      return `<div class="stack"><b class="small">Voice conversation</b>
        <div class="small muted">Talk in a chat speaks with this model: your voice goes to OpenAI and it answers aloud. The full model costs about three times the mini one per minute.</div>
        <div class="row">${sel("talk-model", t.models.map((m) => [m.id, m.name]), t.model)}${sel("talk-voice", t.voices.map((v) => [v, v[0].toUpperCase() + v.slice(1)]), t.voice)}</div></div>`;
    }

    // The model that sees the screen, the Mac's or the phone's, as a picture (`screen_look`).
    function screenHtml() {
      const s = P.view.screen;
      const items = [["", "None"], ...s.models.map((m) => [m.id, m.name])];
      return `<div class="stack cloud-provider"><b>Seeing the screen</b>
        <div class="small muted">When the text of the screen is not enough (a picture, a video, a game), Tachy's agent looks at a screenshot with this model. Each look sends the screenshot to the model's provider. Pick a model that takes pictures above first; the ones OpenRouter lists as text only are left out.</div>
        <select data-cloud="screen">${items.map(([v, l]) => `<option value="${esc(v)}" ${v === s.model ? "selected" : ""}>${esc(l)}</option>`).join("")}</select></div>`;
    }

    function providerHtml(p) {
      const busy = P.busy.endsWith(`:${p.id}`);
      const chips = p.models.map((m) => `<span class="cloud-chip small">${esc(m.name)}<button type="button" class="btn ghost" data-cloud="unpick" data-p="${p.id}" data-id="${esc(m.id)}" aria-label="Remove">x</button></span>`).join("");
      const state = p.key ? "Key saved" : p.own ? "No key (optional)" : "No key";
      const keyLink = p.keys
        ? (opts.open ? `<button type="button" class="btn ghost" data-cloud="keys" data-url="${esc(p.keys)}">Get a key</button>` : `<span class="small faint mono selectable">${esc(p.keys)}</span>`)
        : "";
      const open = P.open === p.id;
      return `<div class="stack cloud-provider" data-p="${p.id}">
        <div class="row"><b>${esc(p.name)}</b>${p.own ? ` <span class="small faint mono">${esc(p.api)}</span>` : ""}<span class="spacer"></span><span class="small muted">${state}</span></div>
        ${open ? `<div class="row cloud-key">
            <input type="password" data-cloud="key" placeholder="${p.key ? "A new key replaces the saved one" : "API key"}" autocomplete="off" spellcheck="false">
            <button type="button" class="btn" data-cloud="save" data-p="${p.id}" ${busy ? "disabled" : ""}>Save</button></div>
          <div class="row">${keyLink}<span class="spacer"></span>
            ${p.key || p.own ? `<button type="button" class="btn" data-cloud="list" data-p="${p.id}" ${busy ? "disabled" : ""}>Models</button>` : ""}
            ${p.key || p.models.length || p.own ? `<button type="button" class="btn ghost danger" data-cloud="forget" data-p="${p.id}">${p.own ? "Remove" : "Forget"}</button>` : ""}</div>
          ${listHtml(p)}
          <div class="row"><input type="text" data-cloud="byid" placeholder="Or a model's id" autocomplete="off" spellcheck="false"><button type="button" class="btn ghost" data-cloud="addid" data-p="${p.id}">Add</button></div>
          ${p.id === "openai" && p.key ? talkHtml() : ""}`
        : `<div class="row">${chips || `<span class="small faint">${p.key ? "No models picked." : ""}</span>`}<span class="spacer"></span><button type="button" class="btn ghost" data-cloud="open" data-p="${p.id}">${p.key || p.models.length ? "Change" : "Set up"}</button></div>`}
        ${open && chips ? `<div class="row cloud-chips">${chips}</div>` : ""}
      </div>`;
    }

    function paint() {
      const v = P.view;
      if (!v) { el.innerHTML = ""; return; }
      el.innerHTML = `<div class="small muted">Chat with a provider's models using your own key. The key stays in ${esc(v.place)}; the messages of a chat that uses a cloud model go to that provider.</div>
        ${v.providers.map(providerHtml).join("")}
        ${v.screen ? screenHtml() : ""}
        ${P.adding ? `<div class="stack cloud-provider">
            <b>A server of your own</b>
            <div class="small muted">Any server with OpenAI's chat API: LM Studio, a llama.cpp server, a company gateway. The address is the part before /chat/completions.</div>
            <input type="text" data-cloud="srv-name" placeholder="Name" autocomplete="off">
            <input type="url" data-cloud="srv-api" placeholder="http://192.168.1.5:1234/v1" autocomplete="off" spellcheck="false">
            <div class="row"><span class="spacer"></span><button type="button" class="btn ghost" data-cloud="srv-cancel">Cancel</button><button type="button" class="btn primary" data-cloud="srv-add">Add</button></div></div>`
        : `<div class="row"><span class="spacer"></span><button type="button" class="btn ghost" data-cloud="srv">Add a server of your own</button></div>`}`;
    }

    async function act(fn, done) {
      try { await fn(); if (done) opts.say(done, false); return true; }
      catch (e) { opts.say(String(e?.message ?? e), true); return false; }
    }

    async function pick(pid, models) {
      if (await act(() => opts.invoke("cloud_pick", { provider: pid, models }))) {
        await refresh();
        opts.changed?.();
      }
    }

    async function list(pid) {
      P.busy = `list:${pid}`; P.list = null; paint();
      try { P.list = { provider: pid, models: await opts.invoke("cloud_list", { provider: pid }) }; }
      catch (err) { opts.say(String(err?.message ?? err), true); }
      P.busy = "";
      paint();
    }

    function provider(pid) { return P.view?.providers.find((p) => p.id === pid); }

    el.addEventListener("click", async (e) => {
      const b = e.target.closest("[data-cloud]");
      if (!b || b.disabled || b.tagName === "INPUT") return;
      const pid = b.dataset.p;
      const p = provider(pid);
      const box = b.closest(".cloud-provider");
      switch (b.dataset.cloud) {
        case "open": P.open = P.open === pid ? "" : pid; P.list = null; P.filter = ""; return paint();
        case "keys": return opts.open?.(b.dataset.url);
        case "save": {
          const input = box.querySelector('[data-cloud="key"]');
          const key = input.value.trim();
          if (!key) return opts.say("Paste the key first.", true);
          P.busy = `save:${pid}`; paint();
          const saved = await act(() => opts.invoke("cloud_key", { provider: pid, key }), "Key saved.");
          P.busy = "";
          await refresh();
          // What to pick comes next: the provider's models, at once.
          return saved ? list(pid) : undefined;
        }
        case "list": return list(pid);
        case "unpick": return pick(pid, p.models.filter((m) => m.id !== b.dataset.id));
        case "addid": {
          const id = box.querySelector('[data-cloud="byid"]').value.trim();
          if (!id || picked(p).has(id)) return;
          return pick(pid, [...p.models, { id, name: id }]);
        }
        case "forget":
          if (!(await act(() => opts.invoke("cloud_remove", { provider: pid })))) return;
          P.open = ""; P.list = null;
          await refresh();
          return opts.changed?.();
        case "srv": P.adding = true; return paint();
        case "srv-cancel": P.adding = false; return paint();
        case "srv-add": {
          const name = el.querySelector('[data-cloud="srv-name"]').value;
          const api = el.querySelector('[data-cloud="srv-api"]').value;
          let id = "";
          if (!(await act(async () => { id = await opts.invoke("cloud_server", { name, api }); }))) return;
          P.adding = false; P.open = id;
          return refresh();
        }
      }
    });

    el.addEventListener("change", async (e) => {
      const t = e.target;
      if (t.dataset.cloud === "talk-model" || t.dataset.cloud === "talk-voice") {
        const model = el.querySelector('[data-cloud="talk-model"]').value;
        const voice = el.querySelector('[data-cloud="talk-voice"]').value;
        if (await act(() => opts.invoke("cloud_talk_set", { model, voice }))) { await refresh(); opts.changed?.(); }
        return;
      }
      if (t.dataset.cloud === "screen") {
        if (await act(() => opts.invoke("cloud_screen_set", { model: t.value }))) { await refresh(); opts.changed?.(); }
        return;
      }
      if (t.dataset.cloud !== "toggle") return;
      const p = provider(t.closest(".cloud-provider").dataset.p);
      const rest = p.models.filter((m) => m.id !== t.dataset.id);
      const context = Number(t.dataset.context) || undefined;
      let levels;
      try { levels = JSON.parse(t.dataset.levels || "null") ?? undefined; } catch {}
      const vision = t.dataset.vision === "" ? undefined : t.dataset.vision === "true";
      pick(p.id, t.checked ? [...rest, { id: t.dataset.id, name: t.dataset.name, context, levels, vision }] : rest);
    });

    el.addEventListener("input", (e) => {
      if (e.target.dataset.cloud !== "filter") return;
      P.filter = e.target.value;
      const at = e.target.selectionStart;
      paint();
      const f = el.querySelector('[data-cloud="filter"]');
      f.focus();
      f.setSelectionRange(at, at);
    });

    el.addEventListener("keydown", (e) => {
      if (e.key !== "Enter") return;
      const which = e.target.dataset.cloud;
      const go = which === "key" ? "save" : which === "byid" ? "addid" : which === "srv-api" ? "srv-add" : "";
      if (!go) return;
      e.preventDefault();
      e.target.closest(".cloud-provider, .stack")?.querySelector(`[data-cloud="${go}"]`)?.click();
    });

    refresh();
    return { refresh };
  }

  const style = document.createElement("style");
  style.textContent = `
    .cloud-provider { padding: 10px 0; border-top: 1px solid color-mix(in srgb, currentColor 12%, transparent); }
    .cloud-provider input[type=password], .cloud-provider input[type=text], .cloud-provider input[type=url], .cloud-list input[type=search] { flex: 1; min-width: 0; }
    .cloud-list { max-height: 320px; overflow: auto; }
    .cloud-model { gap: 8px; align-items: baseline; }
    .cloud-chip { display: inline-flex; align-items: center; gap: 2px; padding: 0 0 0 8px; margin: 2px 4px 2px 0; border-radius: 999px; border: 1px solid color-mix(in srgb, currentColor 20%, transparent); }
    .cloud-chip .btn { padding: 0 8px; min-height: 0; }
    .cloud-chips, .cloud-provider > .row { flex-wrap: wrap; }`;
  document.head.appendChild(style);
  window.CloudUI = { mount };
})();
