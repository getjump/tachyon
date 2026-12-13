"use strict";

const { render, splitThink, chatStream, esc } = window.chatCore;
const invoke = (cmd, args) => window.__TAURI__.core.invoke(cmd, args);
const q = document.getElementById("q");
const out = document.getElementById("out");
const stateEl = document.getElementById("state");
const Q = { asked: "", answer: "", reasoning: "", busy: null, done: false, frame: 0 };

// Replaces only the blocks that differ, from the first one: finished
// paragraphs and code blocks keep their selection and copy buttons while the
// tail streams.
function patch(html) {
  const t = document.createElement("template");
  t.innerHTML = html;
  const next = [...t.content.childNodes];
  let i = 0;
  while (i < next.length && i < out.childNodes.length && out.childNodes[i].isEqualNode(next[i])) i++;
  while (out.childNodes.length > i) out.lastChild.remove();
  for (; i < next.length; i++) out.appendChild(next[i]);
}
function paint() {
  Q.frame = 0;
  const parts = splitThink(Q.answer);
  const answer = parts.answer;
  // Follow the stream only while the reader is at the bottom.
  const stuck = out.scrollHeight - out.scrollTop - out.clientHeight < 40;
  if (answer) patch(render(answer));
  else if (Q.busy) patch(`<span class="faint">${esc(Q.status || ((Q.reasoning || parts.think) ? "Thinking..." : "..."))}</span>`);
  if (stuck) out.scrollTop = out.scrollHeight;
}
const schedule = () => { if (!Q.frame) Q.frame = requestAnimationFrame(paint); };
const say = (t) => { stateEl.textContent = t; };

async function ask(text) {
  const id = Date.now();
  Object.assign(Q, { asked: text, answer: "", reasoning: "", status: "", busy: id, done: false });
  out.innerHTML = "";
  document.body.classList.add("open");
  say("Esc stops.");
  try {
    await chatStream({ id, messages: [{ role: "user", content: text }], temperature: null, max_tokens: null, reasoning: "none" }, (ev) => {
      if (ev.kind === "status") Q.status = ev.text;
      if (ev.kind === "delta") { Q.answer += ev.content; Q.reasoning += ev.reasoning; Q.status = ""; }
      if (ev.kind === "done") { Q.done = true; say(`${ev.tps ? `${ev.tps.toFixed(0)} tok/s. ` : ""}Enter copies and closes.`); }
      if (ev.kind === "error") { out.innerHTML = `<span class="err">${esc(ev.message)}</span>`; say("Esc closes."); }
      schedule();
    });
  } catch (e) {
    out.innerHTML = `<span class="err">${esc(String(e))}</span>`;
  }
  Q.busy = null;
}

q.addEventListener("keydown", async (e) => {
  if (e.key === "Enter" && !e.isComposing) {
    e.preventDefault();
    const text = q.value.trim();
    if (Q.done && text === Q.asked) {
      await invoke("clipboard_set", { text: splitThink(Q.answer).answer.trim() });
      return invoke("quick_hide");
    }
    if (text && !Q.busy) ask(text);
  } else if (e.key === "Escape") {
    e.preventDefault();
    if (Q.busy) { invoke("chat_stop", { id: Q.busy }); say("Stopped."); } else invoke("quick_hide");
  }
});
q.addEventListener("input", () => { if (Q.done && q.value.trim() !== Q.asked) say("Enter asks again."); });
document.getElementById("open-chat").addEventListener("click", () => invoke("open_page", { page: "chat" }));
out.addEventListener("click", (e) => {
  const b = e.target.closest("[data-act=copy-code]");
  if (b) invoke("clipboard_set", { text: b.closest(".md-code").querySelector("pre").textContent });
});
window.addEventListener("focus", () => { q.focus(); q.select(); });
q.focus();
