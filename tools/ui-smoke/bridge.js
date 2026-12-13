// The fake Tauri bridge, injected before the page's own scripts (see
// smoke.mjs). It is one expression: smoke.mjs calls it with the command list
// of the Rust `generate_handler!` and the fixtures of fixtures.js.
//
// A command the page invokes is a failure unless the Rust side registers it
// AND fixtures.js has an answer for it. Failures are collected in
// window.__smokeFailures, not thrown: the app wraps most invokes in
// a catch block and would show a toast instead of failing.
(commands, fixtures) => {
  const registered = new Set(commands);
  const failures = (window.__smokeFailures = []);
  const fail = (msg) => failures.push(msg);

  const calls = (window.__smokeCalls = []);
  async function invoke(cmd, args) {
    calls.push(cmd);
    if (!registered.has(cmd)) {
      fail(`invoke of "${cmd}", which generate_handler! in src/lib.rs does not register`);
      throw `unknown command ${cmd}`;
    }
    if (!Object.hasOwn(fixtures, cmd)) {
      fail(`invoke of "${cmd}" has no fixture: add one to tools/ui-smoke/fixtures.js`);
      throw `no fixture for ${cmd}`;
    }
    const f = fixtures[cmd];
    return typeof f === "function" ? f(args) : f;
  }

  // Tauri's Channel: the page sets onmessage, the fixture pushes events.
  class Channel {
    set onmessage(f) { this.handler = f; }
    get onmessage() { return this.handler; }
    send(e) { if (this.handler) this.handler(e); }
  }

  // Events the backend would push: listeners are kept so a step can emit one.
  const listeners = new Map();
  const listen = async (name, cb) => {
    if (!listeners.has(name)) listeners.set(name, new Set());
    listeners.get(name).add(cb);
    return () => listeners.get(name).delete(cb);
  };
  window.__smokeEmit = (name, payload) => (listeners.get(name) || []).forEach((cb) => cb({ event: name, payload }));

  window.__TAURI__ = { core: { invoke, Channel }, event: { listen } };
};
