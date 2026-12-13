// Two throwaway HTTP servers for the smoke test: the desktop UI's files as
// static assets (the Tauri bridge is injected by the browser, not served), and
// the phone page with a fake of the listener the Mac's Share switch starts.
import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import { extname, join, normalize, sep } from "node:path";

const TYPES = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".woff2": "font/woff2",
  ".json": "application/json",
};

const listen = (server, port) =>
  new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(port, "127.0.0.1", () => resolve(server));
  });

async function sendFile(res, root, path) {
  const file = normalize(join(root, path));
  if (!file.startsWith(root + sep)) return send(res, 403, "text/plain", "forbidden");
  try {
    send(res, 200, TYPES[extname(file)] || "application/octet-stream", await readFile(file));
  } catch {
    send(res, 404, "text/plain", `not found: ${path}`);
  }
}

function send(res, code, type, body) {
  res.writeHead(code, { "content-type": type, "cache-control": "no-store" });
  res.end(body);
}

/** The desktop UI as it is on disk. */
export const serveDesktop = (uiDir, port) =>
  listen(createServer((req, res) => {
    const path = new URL(req.url, "http://x").pathname;
    if (path === "/favicon.ico") return send(res, 204, "image/x-icon", ""); // the app is a webview: no favicon
    sendFile(res, uiDir, path === "/" ? "/index.html" : path);
  }), port);

/** What the real phone server (src/web.rs) serves: its allow-list of assets
 *  and its Content-Security-Policy, so a page that loads a file the Rust side
 *  does not serve, or breaks the policy, fails here too. */
async function phoneAssets(desktopDir) {
  const src = await readFile(join(desktopDir, "src/web.rs"), "utf8");
  const assets = new Map(
    [...src.matchAll(/\(\s*"(\/[^"]*)",\s*\w+,\s*include_bytes!\("\.\.\/([^"]+)"\)/g)].map(([, url, file]) => [url, join(desktopDir, file)]),
  );
  const policy = /const POLICY: &str =\s*((?:"(?:[^"\\]|\\[\s\S])*"\s*)+);/.exec(src)?.[1];
  if (!assets.has("/") || !policy) throw new Error("the asset list or POLICY of src/web.rs was not found");
  const csp = [...policy.matchAll(/"((?:[^"\\]|\\[\s\S])*)"/g)].map((m) => m[1].replace(/\\\n\s*/g, "")).join("");
  return { assets, csp };
}

// What the fake model says, word by word, so the page streams it.
export const THINK = "The user wants list reversal. Mention reverse, reversed and slicing.";
export const ANSWER = "Here is a quick way to **reverse a list** in Python:\n\n```python\nitems = [1, 2, 3]\nitems.reverse()\nprint(items)  # [3, 2, 1]\n```\n\n- `reverse()` works in place\n- `reversed()` returns an iterator\n- slicing `items[::-1]` makes a copy\n\nPick slicing when you need the original intact.";
export const ANSWER_TEXT = "reverse a list";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/** The phone page and its assets, with an OpenAI-style API behind it, like `Share`. */
export const servePhone = async (desktopDir, port) => {
  const { assets, csp } = await phoneAssets(desktopDir);
  const asset = async (res, path) => {
    const file = assets.get(path);
    if (!file) return send(res, 401, "text/plain", "needs the token");
    res.writeHead(200, { "content-type": path === "/" ? TYPES[".html"] : TYPES[extname(file)], "content-security-policy": csp, "cache-control": "no-store" });
    res.end(await readFile(file));
  };
  return listen(createServer(async (req, res) => {
    const path = new URL(req.url, "http://x").pathname;
    const json = (obj, code = 200) => send(res, code, "application/json", JSON.stringify(obj));
    if (req.method === "POST") {
      for await (const _ of req); // drain the body
      if (path !== "/v1/chat/completions") return json({ error: { message: "not in the fake" } }, 404);
      res.writeHead(200, { "content-type": "text/event-stream", "cache-control": "no-store" });
      const chunk = (delta) => res.write(`data: ${JSON.stringify({ choices: [{ delta }] })}\n\n`);
      for (const w of THINK.split(" ")) { chunk({ reasoning_content: `${w} ` }); await sleep(5); }
      for (let i = 0; i < ANSWER.length; i += 4) { chunk({ content: ANSWER.slice(i, i + 4) }); await sleep(5); }
      res.write('data: {"choices":[],"usage":{"completion_tokens":120}}\n\ndata: [DONE]\n\n');
      return res.end();
    }
    if (path === "/v1/models") return json({ object: "list", data: [{ id: "qwen4-35b", object: "model" }] });
    if (path === "/metrics") {
      return send(res, 200, "text/plain", "tachyon_decode_tokens_per_second 92.4\ntachyon_ttft_seconds 0.21\ntachyon_queue_depth 0\n");
    }
    if (["/health", "/v1/health", "/healthz", "/ready"].includes(path)) return json({ status: "ok" });
    asset(res, path);
  }), port);
};
