#!/usr/bin/env node
// UI smoke test: opens every page of the desktop UI and the phone page in a
// headless Chrome against fake backends, sends a chat and waits for the
// streamed reply, opens Models -> Best open models, and fails on any uncaught
// error, unhandled rejection, console.error, failed request, or invoke of a
// command that has no fixture.
//
//   cd tools/ui-smoke && npm ci && node smoke.mjs [--out DIR] [--port N]
//
// Chrome: CHROME_BIN, else the first of the usual install paths (GitHub's
// Ubuntu runners ship google-chrome). --port N serves the desktop UI on N and
// the phone page on N+1; by default the system picks free ports.
//
// What the pages get is derived, not listed here: the registered commands
// from generate_handler! in rust/tachyon-desktop/src/lib.rs, the pages from
// the nav buttons of ui/index.html. Answers are in fixtures.js.
import { existsSync } from "node:fs";
import { mkdir, readFile } from "node:fs/promises";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import puppeteer from "puppeteer-core";
import { ANSWER_TEXT, serveDesktop, servePhone } from "./server.mjs";

const here = dirname(fileURLToPath(import.meta.url));
const desktop = resolve(here, "../../rust/tachyon-desktop");
const arg = (name, dflt) => {
  const i = process.argv.indexOf(`--${name}`);
  return i > 0 ? process.argv[i + 1] : dflt;
};
const outDir = resolve(arg("out", join(here, "out")));
const basePort = Number(arg("port", 0));

const CHROME = [
  process.env.CHROME_BIN,
  "/usr/bin/google-chrome", "/usr/bin/google-chrome-stable", "/usr/bin/chromium", "/usr/bin/chromium-browser",
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  join(process.env.HOME || "", ".local/bin/chromium"),
].find((p) => p && existsSync(p));
if (!CHROME) {
  console.error("no Chrome found: set CHROME_BIN");
  process.exit(2);
}

/** The command names of `generate_handler![...]`: what the Rust side answers to. */
async function registeredCommands() {
  const src = await readFile(join(desktop, "src/lib.rs"), "utf8");
  const body = /generate_handler!\[([\s\S]*?)\]/.exec(src)?.[1];
  if (!body) throw new Error("generate_handler! not found in src/lib.rs");
  const names = body.replace(/\/\/.*$/gm, "").split(",").map((s) => s.trim().split("::").pop()).filter(Boolean);
  if (names.length < 20) throw new Error(`only ${names.length} commands parsed from generate_handler!`);
  return names;
}

const failures = [];
const fail = (where, msg) => {
  failures.push(`[${where}] ${msg}`);
  console.error(`FAIL [${where}] ${msg}`);
};
const log = (msg) => console.log(msg);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/** Opens a page whose errors of every kind land in `failures`. */
async function open(browser, name, { bridge, viewport, mobile = false }) {
  const page = await browser.newPage();
  await page.setViewport(mobile ? { width: 390, height: 844, deviceScaleFactor: 2, isMobile: true, hasTouch: true } : viewport || { width: 1280, height: 860 });
  page.on("pageerror", (e) => fail(name, `uncaught exception or unhandled rejection: ${e.stack || e.message || e}`));
  const reported = new Set(); // a bad response is also a console error and an aborted request: one line is enough
  page.on("console", (m) => {
    if (m.type() !== "error" || /^Failed to load resource/.test(m.text())) return;
    const at = m.location()?.url ? ` (${m.location().url})` : "";
    fail(name, `console.error: ${m.text()}${at}`);
  });
  page.on("requestfailed", (r) => reported.has(r.url()) || fail(name, `request failed: ${r.url()} ${r.failure()?.errorText}`));
  page.on("response", (r) => {
    if (r.status() < 400) return;
    reported.add(r.url());
    fail(name, `HTTP ${r.status()} for ${r.url()}`);
  });
  if (bridge) await page.evaluateOnNewDocument(bridge);
  page.drain = async () => {
    const list = await page.evaluate(() => (window.__smokeFailures || []).splice(0)).catch(() => []);
    for (const m of list) fail(name, m);
  };
  return page;
}

/** One named step: a timeout or a thrown error is a failure with a screenshot. */
async function step(page, name, fn) {
  try {
    await fn();
    await sleep(120); // late errors of the step's last render
    await page.drain();
    log(`ok   ${name}`);
  } catch (e) {
    fail(name, e.message || String(e));
    await page.drain();
  }
  await page.screenshot({ path: join(outDir, `${name.replace(/[^a-z0-9._-]+/gi, "-")}.png`) }).catch(() => {});
}

const visible = (sel) => `(() => { const e = document.querySelector(${JSON.stringify(sel)}); return !!e && !e.hidden && e.getClientRects().length > 0; })()`;

async function desktopPages(browser, url, bridge) {
  const page = await open(browser, "desktop", { bridge });
  await page.goto(url, { waitUntil: "load" });
  await page.waitForSelector("nav button.nav[data-page]");
  const ids = await page.$$eval("button.nav[data-page]", (bs) => bs.map((b) => b.dataset.page));
  log(`desktop pages from the nav: ${ids.join(", ")}`);
  for (const id of ids) {
    await step(page, `desktop-${id}`, async () => {
      await page.click(`button.nav[data-page="${id}"]`);
      await page.waitForFunction(`${visible(`#page-${id}`)} && document.querySelector("#page-${id}").children.length > 0`, { timeout: 5000 });
    });
  }

  await step(page, "chat-stream", async () => {
    await page.click('button.nav[data-page="chat"]');
    await page.waitForFunction(visible("#chat-text"), { timeout: 5000 });
    await page.type("#chat-text", "How do I reverse a list in Python?");
    await page.click("#chat-form .send");
    // It streams: the live bubble is there before the answer is complete.
    await page.waitForSelector(".msg.assistant.live", { timeout: 5000 });
    await page.waitForFunction(
      (text) => { const m = document.querySelector(".msg.assistant:not(.live)"); return !!m && m.textContent.includes(text); },
      { timeout: 15000 }, ANSWER_TEXT,
    );
    if (!(await page.$(".msg.assistant .md-code"))) throw new Error("the reply's code block was not rendered");
  });

  await step(page, "models-best-open", async () => {
    await page.click('button.nav[data-page="models"]');
    await page.waitForSelector('#models-tabs [data-tab="best"]', { visible: true, timeout: 5000 });
    await page.click('#models-tabs [data-tab="best"]');
    await page.waitForSelector("table.board-models tbody tr", { visible: true, timeout: 5000 });
    const count = await page.$eval("#board-count", (e) => e.textContent);
    if (!/of 5 run here/.test(count)) throw new Error(`board count says "${count}", the fixture has 5 ranked models`);
    await page.click('#board-groups [data-g="coding"]');
    await page.waitForSelector("#board-groups .on[data-g=coding]", { timeout: 5000 });
  });
  await page.close();

  // The two small windows share the bridge and the shared scripts.
  for (const name of ["quick", "tachy"]) {
    const w = await open(browser, name, { bridge, viewport: { width: 480, height: 640 } });
    await step(w, `window-${name}`, async () => {
      await w.goto(new URL(`${name}.html`, url).href, { waitUntil: "load" });
      await sleep(300);
    });
    await w.close();
  }
}

async function phonePage(browser, url) {
  const page = await open(browser, "phone", { mobile: true });
  await step(page, "phone-chat", async () => {
    await page.goto(`${url}#token=mocktoken`, { waitUntil: "load" });
    await page.waitForFunction(`${visible("#view-chat")} && ${visible("#view-chat textarea")}`, { timeout: 10000 });
    await page.type("#view-chat textarea", "How do I reverse a list in Python?");
    await page.click("#view-chat .send");
    await page.waitForFunction(
      (text) => { const m = document.querySelector("#view-chat .msg.assistant:not(.live)"); return !!m && m.textContent.includes(text); },
      { timeout: 15000 }, ANSWER_TEXT,
    );
  });
  await page.close();
}

const commands = await registeredCommands();
const fixtures = await readFile(join(here, "fixtures.js"), "utf8");
const bridgeSrc = await readFile(join(here, "bridge.js"), "utf8");
const bridge = `(${bridgeSrc.trim().replace(/;$/, "")})(${JSON.stringify(commands)}, ${fixtures.trim().replace(/;$/, "")});`;

await mkdir(outDir, { recursive: true });
const desktopServer = await serveDesktop(join(desktop, "ui"), basePort);
const phoneServer = await servePhone(desktop, basePort ? basePort + 1 : 0);
const urlOf = (s) => `http://127.0.0.1:${s.address().port}/`;
const browser = await puppeteer.launch({
  executablePath: CHROME,
  headless: true,
  // The pages are local fixtures; the sandbox needs user namespaces that
  // hosted CI images restrict.
  args: ["--no-sandbox", "--disable-gpu", "--force-prefers-reduced-motion"],
});
try {
  log(`chrome ${await browser.version()}, ${commands.length} registered commands`);
  await desktopPages(browser, urlOf(desktopServer), bridge);
  await phonePage(browser, urlOf(phoneServer));
} catch (e) {
  fail("smoke", e.stack || String(e));
} finally {
  await browser.close();
  desktopServer.close();
  phoneServer.close();
}

if (failures.length) {
  console.error(`\n${failures.length} failure(s); screenshots in ${outDir}`);
  process.exit(1);
}
log(`\nui smoke passed; screenshots in ${outDir}`);
