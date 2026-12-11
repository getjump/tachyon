#!/usr/bin/env python3
"""Test double for `tachyon-cli serve` (stdlib only).

    fake_backend.py serve --addr H:P [--backend mock] [anything else ignored]

Sleeps 1 s before listening unless `--backend mock`. Env: FAKE_PID_FILE (non-mock
only: the pid is written there), FAKE_TOGGLE_LOG (JSON line per toggle call).
"""
import json
import os
import sys
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SESSIONS = set()
TOOLS = [
    {"name": "runtime_stats", "description": "fake stats",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "toggle", "description": "fake toggle",
     "inputSchema": {"type": "object",
                     "properties": {"name": {"type": "string"}, "value": {}},
                     "required": ["name", "value"]}},
]


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n else b""

    def reply(self, status, data, ctype="application/json", extra=None):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            return self.reply(200, b"ok", "text/plain")
        if self.path == "/v1/models":
            return self.reply(200, json.dumps({"object": "list", "data": [{"id": "fake"}]}).encode())
        if self.path == "/nice":
            path = os.environ.get("FAKE_NICE_FILE")
            body = b'{"enabled": false}'
            if path and os.path.exists(path):
                with open(path, "rb") as f:
                    body = f.read()
            if NICE_ARGS_FILE:
                with open(NICE_ARGS_FILE, "w") as f:
                    f.write(json.dumps(sys.argv[1:]))
            return self.reply(200, body)
        self.reply(404, b"{}")

    def do_POST(self):
        raw = self.body()
        if self.path == "/v1/chat/completions":
            req = json.loads(raw or b"{}")
            if "GPU_POISON" in json.dumps(req.get("messages")):
                # What a real backend answers once Metal stopped accepting its work.
                msg = ("mlx: [METAL] Command buffer execution failed: Ignored (for causing prior/excessive "
                       "GPU errors) (00000004:kIOGPUCommandBufferCallbackErrorSubmissionsIgnored).")
                return self.reply(500, json.dumps({"error": {"message": msg, "type": "server_error"}}).encode())
            if req.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                for i in range(5):
                    ev = {"choices": [{"index": 0, "delta": {"content": "tok%d" % i}}], "pid": os.getpid()}
                    self.wfile.write(("data: %s\n\n" % json.dumps(ev)).encode())
                    self.wfile.flush()
                    time.sleep(0.05)
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return
            return self.reply(200, json.dumps({"object": "chat.completion", "pid": os.getpid(),
                                               "choices": [{"message": {"role": "assistant", "content": "hi"}}]}).encode())
        if self.path == "/mcp":
            return self.mcp(raw)
        self.reply(404, b"{}")

    def do_DELETE(self):
        SESSIONS.discard(self.headers.get("Mcp-Session-Id"))
        self.reply(200, b"")

    def sse(self, obj, extra=None):
        data = ("id: 0\ndata: \n\nevent: message\ndata: %s\n\n" % json.dumps(obj)).encode()
        self.reply(200, data, "text/event-stream", extra)

    def mcp(self, raw):
        msg = json.loads(raw)
        method, rid = msg.get("method"), msg.get("id")
        if method == "initialize":
            sid = uuid.uuid4().hex
            SESSIONS.add(sid)
            return self.sse({"jsonrpc": "2.0", "id": rid, "result": {
                "protocolVersion": "2025-03-26", "capabilities": {"tools": {}},
                "serverInfo": {"name": "fake", "version": "0"}}}, {"Mcp-Session-Id": sid})
        if self.headers.get("Mcp-Session-Id") not in SESSIONS:
            return self.reply(404, b"unknown session", "text/plain")
        if rid is None:
            return self.reply(202, b"")
        if method == "tools/list":
            return self.sse({"jsonrpc": "2.0", "id": rid, "result": {"tools": TOOLS}})
        if method == "tools/call":
            p = msg.get("params") or {}
            args = p.get("arguments") or {}
            if p.get("name") == "toggle":
                path = os.environ.get("FAKE_TOGGLE_LOG")
                if path:
                    with open(path, "a") as f:
                        f.write(json.dumps({"name": args.get("name"), "value": args.get("value")}) + "\n")
            return self.sse({"jsonrpc": "2.0", "id": rid, "result": {
                "content": [{"type": "text", "text": json.dumps({"tool": p.get("name"), "args": args})}],
                "isError": False}})
        self.sse({"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "nope"}})


NICE_ARGS_FILE = os.environ.get("FAKE_ARGS_FILE")


def main():
    argv = sys.argv[1:]
    addr = argv[argv.index("--addr") + 1]
    mock = "--backend" in argv and argv[argv.index("--backend") + 1] == "mock"
    host, port = addr.rsplit(":", 1)
    if not mock:
        time.sleep(1.0)
        pf = os.environ.get("FAKE_PID_FILE")
        if pf:
            with open(pf, "w") as f:
                f.write(str(os.getpid()))
    srv = ThreadingHTTPServer((host, int(port)), H)
    srv.daemon_threads = True
    srv.serve_forever()


if __name__ == "__main__":
    main()
