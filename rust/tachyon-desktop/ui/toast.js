"use strict";

/* One notice component for the window and the phone page. The markup and the
   behaviour are the same on both; where the stack sits is CSS (app.css,
   mobile.css), and a surface whose free edge moves (the phone's composer and
   tab bar) sets `toast.anchor`.

     toast(text, { kind, timeout, actions, key, onDismiss })

   kind       "info" (default), "warn", "error": the dot and the live-region role.
   timeout    ms until it goes away; 0 keeps it. A notice with an action is
              never timed out, because the action is why it is there.
   key        one notice per key: a second call with the same key is ignored
              while the first is up, so a source that reports the same state
              on every poll does not stack copies. Without a key, the same
              text and kind restart the one on screen instead.
   onDismiss  called when the person closes it (the x or an action), not when
              the timeout or `toast.dismiss` does.

   Returns { dismiss() }. `toast.dismiss(key)` closes by key. */
(() => {
  const DEFAULT_MS = 5000;
  /* Five stacked notices already hide the page; older timed ones give way. */
  const MAX = 4;
  const X = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4 4l8 8M12 4l-8 8"/></svg>';
  const live = new Set();
  let box = null;

  function stack() {
    if (box) return box;
    box = document.createElement("div");
    box.className = "toasts";
    box.id = "toasts";
    box.setAttribute("aria-live", "polite");
    document.body.appendChild(box);
    return box;
  }

  function close(t, byUser) {
    if (!live.delete(t)) return;
    clearTimeout(t.timer);
    t.el.remove();
    if (byUser && t.opts.onDismiss) t.opts.onDismiss();
  }

  function arm(t, ms) {
    clearTimeout(t.timer);
    if (ms > 0) t.timer = setTimeout(() => close(t, false), ms);
  }

  function build(t, text, kind, actions) {
    const el = document.createElement("div");
    el.className = `toast ${kind}`;
    el.setAttribute("role", kind === "error" ? "alert" : "status");
    if (t.opts.key != null) el.dataset.key = t.opts.key;

    const dot = document.createElement("span");
    dot.className = "toast-dot";
    const body = document.createElement("div");
    body.className = "toast-body";
    const msg = document.createElement("div");
    msg.className = "toast-text";
    msg.textContent = text;
    body.append(msg);
    if (actions.length) {
      const acts = document.createElement("div");
      acts.className = "toast-acts";
      actions.forEach((a, i) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = i === 0 ? "btn primary" : "btn";
        b.textContent = a.label;
        b.addEventListener("click", () => {
          close(t, true);
          if (a.run) a.run();
        });
        acts.append(b);
      });
      body.append(acts);
    }
    const x = document.createElement("button");
    x.type = "button";
    x.className = "toast-x";
    x.setAttribute("aria-label", "Dismiss");
    x.innerHTML = X;
    x.addEventListener("click", () => close(t, true));
    el.append(dot, body, x);

    /* A notice someone is reading or aiming at must not leave under them. */
    el.addEventListener("pointerenter", () => clearTimeout(t.timer));
    el.addEventListener("pointerleave", () => arm(t, t.ms ? Math.min(t.ms, 2000) : 0));
    return el;
  }

  function toast(text, opts = {}) {
    const kind = opts.kind || "info";
    const actions = opts.actions || [];
    text = String(text ?? "");
    const same = [...live].find((t) => (opts.key != null ? t.opts.key === opts.key : t.opts.key == null && t.text === text && t.kind === kind));
    const ms = actions.length ? 0 : opts.timeout ?? DEFAULT_MS;
    if (same) {
      if (opts.key == null) arm(same, ms);
      return { dismiss: () => close(same, false) };
    }
    const t = { opts, text, kind, ms, timer: 0, el: null };
    t.el = build(t, text, kind, actions);
    const host = stack();
    if (toast.anchor) host.style.setProperty("--toast-inset", `${toast.anchor()}px`);
    host.append(t.el);
    live.add(t);
    arm(t, ms);
    for (const old of live) {
      if (live.size <= MAX) break;
      if (old !== t && old.ms) close(old, false);
    }
    return { dismiss: () => close(t, false) };
  }

  toast.dismiss = (key) => {
    for (const t of live) if (t.opts.key === key) close(t, false);
  };
  /* The keys of the notices on screen, for a source that mirrors a list. */
  toast.keys = () => [...live].map((t) => t.opts.key).filter((k) => k != null);
  toast.anchor = null;

  window.toast = toast;
})();
