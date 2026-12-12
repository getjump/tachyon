#!/usr/bin/env python3
"""Recording proxy for OpenAI-compatible servers (stdlib only).

Sits between an agent harness (omp, Claude Code via a gateway, Codex CLI) and any
server, streams every response through unchanged and saves each generation request
body in order, so the same session can be replayed against other engines with
`replay.py`:

    python3 proxy.py --listen 127.0.0.1:9100 --upstream http://127.0.0.1:9000 --out sessions/omp-01
    # point the harness at http://127.0.0.1:9100/v1 and work as usual

Saved: <out>/0001.json = {"path", "t", "headers", "body"}. Only the headers that
change how a server treats the request are kept (`KEEP`: the session and prefix
declarations tachyon's snapshot store uses); never keys or cookies.
"""
import argparse
import http.client
import json
import os
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

GENERATION = ("/chat/completions", "/completions", "/responses", "/messages")
HOP = {"connection", "keep-alive", "transfer-encoding", "host", "content-length", "accept-encoding"}
KEEP = ("x-tachyon-session", "x-tachyon-prefix")


class State:
    lock = threading.Lock()
    seq = 0
    out = ""
    upstream = urllib.parse.urlsplit("http://127.0.0.1:9000")


def save(path, headers, body):
    with State.lock:
        State.seq += 1
        n = State.seq
    try:
        parsed = json.loads(body)
    except ValueError:
        return
    kept = {k.lower(): v for k, v in headers.items() if k.lower() in KEEP}
    rec = {"path": path, "t": time.time(), "headers": kept, "body": parsed}
    tmp = os.path.join(State.out, f".{n:04d}.json")
    with open(tmp, "w") as f:
        json.dump(rec, f)
    os.replace(tmp, os.path.join(State.out, f"{n:04d}.json"))


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def forward(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b""
        if self.command == "POST" and self.path.split("?")[0].endswith(GENERATION):
            save(self.path, self.headers, body)
        up = State.upstream
        conn_cls = http.client.HTTPSConnection if up.scheme == "https" else http.client.HTTPConnection
        conn = conn_cls(up.hostname, up.port or (443 if up.scheme == "https" else 80), timeout=3600)
        headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
        base = up.path.rstrip("/")
        conn.request(self.command, base + self.path, body=body or None, headers=headers)
        resp = conn.getresponse()
        self.send_response(resp.status)
        for k, v in resp.getheaders():
            if k.lower() not in HOP:
                self.send_header(k, v)
        self.send_header("Connection", "close")
        self.end_headers()
        while True:
            chunk = resp.read1(65536)
            if not chunk:
                break
            self.wfile.write(chunk)
            self.wfile.flush()
        conn.close()
        self.close_connection = True

    do_GET = do_POST = do_DELETE = forward


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--listen", default="127.0.0.1:9100")
    ap.add_argument("--upstream", default="http://127.0.0.1:9000")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    State.out = a.out
    State.seq = len([f for f in os.listdir(a.out) if f.endswith(".json")])
    State.upstream = urllib.parse.urlsplit(a.upstream)
    host, port = a.listen.rsplit(":", 1)
    print(f"recording {a.listen} -> {a.upstream} into {a.out} (from #{State.seq + 1})", flush=True)
    ThreadingHTTPServer((host, int(port)), Handler).serve_forever()


if __name__ == "__main__":
    main()
