#!/usr/bin/env python3
"""On-demand launcher for `tachyon-cli serve` (stdlib only, Python 3.9).

Reverse proxy + process supervisor + lightweight MCP gateway. The ~30 GB model
process is started on the first request that needs it and stopped after an idle
period. See README.md.

    tachyon_ondemand.py [flags] -- /path/tachyon-cli serve --ablation X --mcp-control
"""
import argparse
import http.client
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

GENERATION_SUFFIX = ("/chat/completions", "/completions", "/responses", "/messages")
HOP = {"connection", "keep-alive", "transfer-encoding", "host", "content-length",
       "accept-encoding", "proxy-connection", "te", "trailer", "upgrade"}
KNOWN_PROTOCOLS = ("2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25")
DEFAULT_PROTOCOL = "2025-03-26"
HEALTH_POLL = 0.5
# SIGTERM to SIGKILL. The backend writes its longest prefix snapshot (~1.1 GB at 50k
# tokens) to the SSD on SIGTERM (TACHYON_PREFIX_DISK); a nearly full or busy disk can
# take tens of seconds.
STOP_GRACE = 60.0
KILL_WAIT = 300.0  # seconds to wait for a SIGKILLed backend to exit
# After a Metal command buffer error macOS may refuse every later submission of the
# process ("Ignored (for causing prior/excessive GPU errors)"): the backend stays up
# but fails all requests, so a reply carrying this marker unloads it.
GPU_FAULT = b"kIOGPUCommandBuffer"


def log(msg):
    sys.stderr.write("%s [ondemand] %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg))
    sys.stderr.flush()


def err_obj(message, code, typ="server_error"):
    return {"error": {"message": message, "type": typ, "code": code}}


class BackendError(Exception):
    def __init__(self, status, code, message):
        Exception.__init__(self, message)
        self.status = status
        self.code = code
        self.message = message


def pid_alive(pid):
    if not pid or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def pid_cmdline(pid):
    try:
        out = subprocess.run(["ps", "-p", str(pid), "-o", "command="], stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, timeout=5)
        return out.stdout.decode("utf-8", "replace").strip()
    except Exception:
        return ""


def killpg(pid, sig):
    try:
        os.killpg(pid, sig)
    except (ProcessLookupError, PermissionError):
        pass
    except OSError:
        try:
            os.kill(pid, sig)
        except OSError:
            pass


def available_gb():
    """free + inactive + speculative + purgeable pages, in GB (None if vm_stat fails).

    A rough "what a new 30 GB process can get without heavy swapping": inactive
    pages are reclaimable, compressed and wired ones are not.
    """
    try:
        out = subprocess.run(["vm_stat"], stdout=subprocess.PIPE, universal_newlines=True,
                             timeout=5).stdout
    except Exception:
        return None
    page = 16384
    m = re.search(r"page size of (\d+) bytes", out)
    if m:
        page = int(m.group(1))
    total = 0
    for key in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"):
        m = re.search(key + r":\s+(\d+)", out)
        if m:
            total += int(m.group(1))
    return total * page / 1e9


def pressure_level():
    """kern.memorystatus_vm_pressure_level: 1 normal, 2 warning, 4 critical (None if unknown)."""
    try:
        out = subprocess.run(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"],
                             capture_output=True, text=True, timeout=2).stdout
        return int(out.strip())
    except Exception:
        return None


NICE_MEMORY_REASONS = {"pressure", "critical", "swapout", "swapout-heavy"}
NICE_EXIT_CODE = 75


def free_disk_gb():
    """Free space on the volume that holds the swap files, in GB (None if unknown)."""
    for path in ("/System/Volumes/VM", "/"):
        try:
            st = os.statvfs(path)
        except OSError:
            continue
        return st.f_bavail * st.f_frsize / 1e9
    return None


def top_memory(n=3):
    try:
        out = subprocess.run(["top", "-l", "1", "-o", "mem", "-n", str(n), "-stats", "command,mem"],
                             stdout=subprocess.PIPE, universal_newlines=True, timeout=10).stdout
    except Exception:
        return ""
    rows = [l.split() for l in out.splitlines() if l.strip()]
    i = next((k for k, r in enumerate(rows) if r[:1] == ["COMMAND"]), None)
    if i is None:
        return ""
    return ", ".join("%s %s" % (" ".join(r[:-1]), r[-1]) for r in rows[i + 1:i + 1 + n])


def write_json_atomic(path, obj):
    tmp = "%s.tmp.%d" % (path, os.getpid())
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


# --------------------------------------------------------------------------- MCP client

class McpHttpError(Exception):
    def __init__(self, status, body):
        Exception.__init__(self, "MCP HTTP %s: %s" % (status, body[:200]))
        self.status = status


class McpClient(object):
    """Minimal MCP Streamable HTTP client. Parses JSON or SSE `data:` responses."""

    def __init__(self, host, port):
        self.host = host
        self.port = port
        self.sid = None
        self.protocol = None
        self._seq = 0
        self._mu = threading.Lock()

    def _next_id(self):
        with self._mu:
            self._seq += 1
            return self._seq

    def _post(self, payload, want_id, timeout):
        headers = {"Content-Type": "application/json",
                   "Accept": "application/json, text/event-stream"}
        if self.sid:
            headers["Mcp-Session-Id"] = self.sid
        if self.protocol:
            headers["MCP-Protocol-Version"] = self.protocol
        conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        try:
            conn.request("POST", "/mcp", body=json.dumps(payload).encode("utf-8"), headers=headers)
            resp = conn.getresponse()
            if resp.status >= 400:
                raise McpHttpError(resp.status, resp.read(2000).decode("utf-8", "replace"))
            sid = resp.getheader("Mcp-Session-Id")
            if sid:
                self.sid = sid
            if want_id is None:
                resp.read()
                return None
            ctype = (resp.getheader("Content-Type") or "").lower()
            if "text/event-stream" in ctype:
                return self._read_sse(resp, want_id)
            raw = resp.read()
            data = json.loads(raw.decode("utf-8"))
            for m in (data if isinstance(data, list) else [data]):
                if self._matches(m, want_id):
                    return m
            raise ValueError("no JSON-RPC response with id %r" % (want_id,))
        finally:
            conn.close()

    @staticmethod
    def _matches(m, want_id):
        return (isinstance(m, dict) and m.get("id") == want_id
                and ("result" in m or "error" in m))

    def _read_sse(self, resp, want_id):
        buf = []

        def flush():
            if not buf:
                return None
            text = "\n".join(buf)
            del buf[:]
            try:
                m = json.loads(text)
            except ValueError:
                return None
            return m if self._matches(m, want_id) else None

        while True:
            line = resp.readline()
            if not line:
                m = flush()
                if m is not None:
                    return m
                raise ValueError("SSE stream ended without response id %r" % (want_id,))
            line = line.decode("utf-8", "replace").rstrip("\r\n")
            if line == "":
                m = flush()
                if m is not None:
                    return m
            elif line.startswith("data:"):
                v = line[5:]
                buf.append(v[1:] if v.startswith(" ") else v)

    def request(self, method, params=None, timeout=3600):
        rid = self._next_id()
        msg = {"jsonrpc": "2.0", "id": rid, "method": method}
        if params is not None:
            msg["params"] = params
        return self._post(msg, rid, timeout)

    def notify(self, method, params=None, timeout=30):
        msg = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        self._post(msg, None, timeout)

    def initialize(self, timeout=60):
        m = self.request("initialize", {"protocolVersion": DEFAULT_PROTOCOL, "capabilities": {},
                                        "clientInfo": {"name": "tachyon-ondemand", "version": "1"}},
                         timeout=timeout)
        if "error" in m:
            raise ValueError("initialize failed: %s" % (m["error"],))
        res = m.get("result") or {}
        self.protocol = res.get("protocolVersion") or DEFAULT_PROTOCOL
        self.notify("notifications/initialized")
        return res

    def list_tools(self, timeout=60):
        tools, cursor = [], None
        for _ in range(50):
            m = self.request("tools/list", {"cursor": cursor} if cursor else None, timeout=timeout)
            if "error" in m:
                raise ValueError("tools/list failed: %s" % (m["error"],))
            res = m.get("result") or {}
            tools.extend(res.get("tools") or [])
            cursor = res.get("nextCursor")
            if not cursor:
                break
        return tools

    def close(self):
        if not self.sid:
            return
        try:
            conn = http.client.HTTPConnection(self.host, self.port, timeout=3)
            conn.request("DELETE", "/mcp", headers={"Mcp-Session-Id": self.sid})
            conn.getresponse().read()
            conn.close()
        except Exception:
            pass


# --------------------------------------------------------------------------- launcher core

class Launcher(object):
    def __init__(self, args, cmd):
        self.a = args
        self.cmd = list(cmd)
        self.state_dir = args.state_dir
        self.backend_log = os.path.join(self.state_dir, "backend.log")
        self.state_file = os.path.join(self.state_dir, "state.json")
        self.cache_file = os.path.join(self.state_dir, "mcp_cache.json")
        self.toggles_file = os.path.join(self.state_dir, "toggles.json")
        self.models = [m.strip() for m in args.models.split(",") if m.strip()]
        self.created = int(time.time())

        self.lifecycle = threading.RLock()   # serializes start/stop/ensure
        self._mu = threading.Lock()          # guards the fields below (short sections only)
        self.state = "stopped"
        self.proc = None
        self.gen = 0
        self.started_at = None
        self.load_seconds = None
        self.active = 0
        self.last_activity = time.time()
        self.lock_owned = False
        self.last_error = None
        self.gpu_fault = None   # pid of a backend that answered with a Metal command buffer error
        self.nice_since = None
        self.nice_why = None
        self._nice_checked = 0.0
        self._nice_last = None
        self.fail_seq = 0
        self.fail_exc = None
        self.shutting_down = False
        self.stop_event = threading.Event()

        self._mcp = None
        self._mcp_gen = -1
        self._mcp_lock = threading.Lock()

        self.mcp_data = None                  # {"initialize": {...}, "tools": [...]}
        self.probe_done = threading.Event()
        self.probe_proc = None

    # ---- bookkeeping
    def write_state(self):
        with self._mu:
            bpid = self.proc.pid if self.proc is not None and self.proc.poll() is None else None
            obj = {"launcher_pid": os.getpid(), "backend_pid": bpid,
                   "lock_owned": self.lock_owned, "backend_cmd": self.cmd[:1]}
        try:
            write_json_atomic(self.state_file, obj)
        except OSError as e:
            log("cannot write state.json: %s" % e)

    def status(self):
        with self._mu:
            now = time.time()
            alive = self.proc is not None and self.proc.poll() is None
            return {
                "state": self.state,
                "backend_pid": self.proc.pid if alive else None,
                "uptime_seconds": round(now - self.started_at, 1) if alive and self.started_at else None,
                "load_seconds": self.load_seconds,
                "idle_seconds": round(now - self.last_activity, 1),
                "active_requests": self.active,
                "lock_owned": self.lock_owned,
                "last_error": self.last_error,
                "launcher_pid": os.getpid(),
                "backend_port": self.a.backend_port,
                "models": self.models,
                "idle_limit_seconds": self.a.idle_seconds,
                "nice": self.a.nice,
                "nice_pressure": self.nice_why,
                "nice_pressure_seconds": round(now - self.nice_since, 1) if self.nice_since else None,
                "persisted_toggles": self.load_toggles(),
            }

    def tail_log(self, n=20):
        try:
            with open(self.backend_log, "rb") as f:
                f.seek(0, os.SEEK_END)
                size = f.tell()
                f.seek(max(0, size - 65536))
                data = f.read().decode("utf-8", "replace")
            return "\n".join(data.splitlines()[-n:])
        except OSError:
            return ""

    # ---- lock
    def _take_lock(self):
        if self.lock_owned:
            return
        deadline = time.time() + self.a.lock_wait_seconds
        warned = False
        while True:
            try:
                os.mkdir(self.a.lock)
                with self._mu:
                    self.lock_owned = True
                return
            except FileExistsError:
                pass
            except OSError as e:
                raise BackendError(502, "backend_start_failed",
                                   "cannot create model lock %s: %s" % (self.a.lock, e))
            if self.shutting_down:
                raise BackendError(503, "shutting_down", "launcher is shutting down")
            if time.time() >= deadline:
                raise BackendError(
                    503, "model_busy",
                    "model lock %s is held by another process (benchmark?); retry later" % self.a.lock)
            if not warned:
                log("model lock %s is held by someone else, waiting up to %ss"
                    % (self.a.lock, self.a.lock_wait_seconds))
                warned = True
            time.sleep(0.25)

    def _release_lock(self):
        with self._mu:
            owned = self.lock_owned
            self.lock_owned = False
        if owned:
            try:
                os.rmdir(self.a.lock)
            except OSError as e:
                log("cannot remove lock %s: %s" % (self.a.lock, e))

    # ---- process control
    def _kill_proc(self, grace):
        proc = self.proc
        if proc is None:
            return
        if proc.poll() is None:
            killpg(proc.pid, signal.SIGTERM)
            deadline = time.time() + grace
            while proc.poll() is None and time.time() < deadline:
                time.sleep(0.1)
            if proc.poll() is None:
                log("backend pid %d ignored SIGTERM for %ss, sending SIGKILL" % (proc.pid, grace))
                killpg(proc.pid, signal.SIGKILL)
                # A backend killed in the middle of a GPU submit stays in the
                # kernel and keeps its Metal memory (~35 GB) until it exits
                # (seen: 60 s). Releasing the lock earlier lets the next
                # request load a second copy on top of it.
                t0 = time.time()
                try:
                    proc.wait(timeout=KILL_WAIT)
                    waited = time.time() - t0
                    if waited > 5:
                        log("backend pid %d exited %.0fs after SIGKILL" % (proc.pid, waited))
                except subprocess.TimeoutExpired:
                    log("backend pid %d still exiting %.0fs after SIGKILL; its memory may still be held"
                        % (proc.pid, KILL_WAIT))
        else:
            proc.poll()

    def _cleanup(self, state="stopped"):
        """Forget the process, drop the MCP session, release the lock. Lifecycle lock held."""
        with self._mu:
            self.proc = None
            self.state = state
            self.started_at = None
        self._reset_mcp(None)
        self._release_lock()
        self.write_state()

    def _stop_locked(self, reason, grace=STOP_GRACE):
        if self.proc is None:
            self._release_lock()
            return False
        pid = self.proc.pid
        with self._mu:
            self.state = "stopping"
        log("stopping backend pid %d (%s)" % (pid, reason))
        c = self._mcp
        if c is not None:
            c.close()
        self._kill_proc(grace)
        self._cleanup()
        log("backend stopped")
        return True

    def unload(self):
        with self.lifecycle:
            return self._stop_locked("unload requested")

    def flag_gpu_fault(self):
        """A reply carried GPU_FAULT: the reaper unloads the current backend on its next tick."""
        with self._mu:
            proc = self.proc
            if proc is not None:
                self.gpu_fault = proc.pid
        if proc is not None:
            log("backend pid %d answered with a GPU command buffer error; unloading it" % proc.pid)

    def reap_check(self):
        """One reaper tick: detect dead backend / idle expiry."""
        if not self.lifecycle.acquire(False):
            return
        try:
            proc = self.proc
            if proc is None:
                return
            rc = proc.poll()
            if rc is not None and self.state in ("ready", "starting"):
                if self.state == "ready":
                    if rc == NICE_EXIT_CODE:
                        log("backend left under critical memory pressure (nice, code %s); releasing lock" % rc)
                        what = "backend exited to give memory back under critical pressure (nice)"
                    else:
                        log("backend exited on its own (code %s); releasing lock" % rc)
                        what = "backend exited unexpectedly (code %s)" % rc
                    with self._mu:
                        self.last_error = "%s\n%s" % (what, self.tail_log())
                    self._cleanup()
                return
            if self.state != "ready":
                return
            with self._mu:
                fault, self.gpu_fault = self.gpu_fault, None
            if fault is not None and fault == proc.pid:
                # In-flight requests of a poisoned process fail anyway: stop it now.
                with self._mu:
                    self.last_error = "backend unloaded after a GPU command buffer error (pid %d)" % proc.pid
                self._stop_locked("GPU command buffer error")
                return
            with self._mu:
                idle = time.time() - self.last_activity
                busy = self.active > 0
            if not busy and idle > self.a.idle_seconds:
                self._stop_locked("idle for %.0fs" % idle)
                return
            if self.a.nice:
                self._nice_check(busy)
        finally:
            self.lifecycle.release()

    def _nice_signal(self):
        """Why the machine is short of memory, or None: the backend's nice level when it
        answers, else the kernel's pressure level. Polled at most every 2 s."""
        now = time.time()
        if now - self._nice_checked < 2.0:
            return self._nice_last
        self._nice_checked = now
        why = None
        answered = False
        try:
            conn = http.client.HTTPConnection("127.0.0.1", self.a.backend_port, timeout=1)
            try:
                conn.request("GET", "/nice")
                r = conn.getresponse()
                body = json.loads(r.read() or b"{}")
            finally:
                conn.close()
            if r.status == 200 and body.get("enabled"):
                answered = True
                mem = NICE_MEMORY_REASONS & set(str(body.get("reasons", "")).split("+"))
                if body.get("level") in ("shed", "hold") and mem:
                    why = "backend %s: %s" % (body["level"], "+".join(sorted(mem)))
        except Exception:
            pass
        if not answered:
            level = pressure_level()
            if level is not None and level >= 2:
                why = "kern.memorystatus_vm_pressure_level=%d" % level
        self._nice_last = why
        return why

    def _nice_check(self, busy):
        why = None if busy else self._nice_signal()
        now = time.time()
        with self._mu:
            if why is None:
                if self.nice_since is not None:
                    log("nice: pressure cleared or a request arrived; backend stays loaded")
                self.nice_since, self.nice_why = None, None
                return
            if self.nice_since is None:
                self.nice_since, self.nice_why = now, why
                log("nice: memory pressure while idle (%s); unloading in %.0fs unless it clears"
                    % (why, self.a.nice_unload_seconds))
                return
            self.nice_why = why
            held = now - self.nice_since
        if held >= self.a.nice_unload_seconds:
            with self._mu:
                self.nice_since, self.nice_why = None, None
            self._stop_locked("nice: memory pressure while idle for %.0fs (%s)" % (held, why))

    def reaper_loop(self):
        while not self.stop_event.wait(0.5):
            try:
                self.reap_check()
            except Exception as e:
                log("reaper error: %r" % (e,))

    # ---- start
    def rotate_backend_log(self):
        """Move backend.log to backend.<mtime UTC>.log, keep the newest --keep-logs of them
        (and at most --keep-logs-mb in total, newest always kept)."""
        if os.path.exists(self.backend_log):
            stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(os.path.getmtime(self.backend_log)))
            dest = os.path.join(self.state_dir, "backend.%s.log" % stamp)
            n = 1
            while os.path.exists(dest):
                dest = os.path.join(self.state_dir, "backend.%s.%d.log" % (stamp, n))
                n += 1
            os.replace(self.backend_log, dest)
        rotated = []
        for name in os.listdir(self.state_dir):
            if re.match(r"^backend\.\d{8}T\d{6}Z(\.\d+)?\.log$", name):
                path = os.path.join(self.state_dir, name)
                try:
                    rotated.append((os.path.getmtime(path), name, path, os.path.getsize(path)))
                except OSError:
                    pass
        rotated.sort(reverse=True)
        budget = int(self.a.keep_logs_mb * 1024 * 1024)
        kept = total = 0
        for _, name, path, size in rotated:
            total += size
            if kept >= max(1, self.a.keep_logs) or (kept >= 1 and total > budget):
                try:
                    os.remove(path)
                except OSError:
                    pass
            else:
                kept += 1

    def _spawn(self):
        self.rotate_backend_log()
        logf = open(self.backend_log, "ab")
        cmd = list(self.cmd)
        if self.a.nice and "--nice" not in cmd:
            cmd.append("--nice")
        cmd += ["--addr", "127.0.0.1:%d" % self.a.backend_port]
        try:
            proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=logf,
                                    stderr=subprocess.STDOUT, start_new_session=True)
        finally:
            logf.close()
        return proc

    def _health_ok(self):
        try:
            conn = http.client.HTTPConnection("127.0.0.1", self.a.backend_port, timeout=2)
            try:
                conn.request("GET", "/health")
                r = conn.getresponse()
                r.read()
                return r.status == 200
            finally:
                conn.close()
        except Exception:
            return False

    def _fail_start(self, status, code, message):
        with self._mu:
            self.last_error = message
        log("start failed: %s" % message.splitlines()[0])
        if self.proc is not None:
            self._kill_proc(5)
        self._cleanup()
        raise BackendError(status, code, message)

    def _start_locked(self):
        avail = available_gb()
        need = self.a.min_available_gb
        if self.a.nice and need > 0:
            need += self.a.nice_headroom_gb
        if avail is not None and avail < need:
            # Short of free memory: the backend wires its weights (TACHYON_WIRED_MB),
            # so macOS makes room by compressing other processes and swapping them
            # out. Allowed only while the swap volume keeps --swap-reserve-gb free
            # after the whole deficit lands there (compression only helps).
            deficit = need - avail
            disk = free_disk_gb()
            reserve = None if self.a.nice else self.a.swap_reserve_gb
            if reserve is not None and disk is not None and disk - deficit >= reserve:
                log("starting with %.1f GB available: up to %.1f GB of other processes go to "
                    "compression/swap (disk free %.1f GB, reserve %.0f GB)" % (avail, deficit, disk, reserve))
            else:
                if reserve is None:
                    why = "Free memory and retry."
                else:
                    why = ("Pushing %.1f GB to swap would leave %s GB on disk, reserve is %.0f GB. "
                           "Free memory or disk and retry." % (
                               deficit, "?" if disk is None else "%.1f" % (disk - deficit), reserve))
                msg = ("not enough free memory to load the model: %.1f GB available, need %.0f GB "
                       "(largest: %s). %s" % (avail, need, top_memory(), why))
                with self._mu:
                    self.last_error = msg
                log("refusing to start: " + msg)
                raise BackendError(503, "insufficient_memory", msg)
        with self._mu:
            self.state = "starting"
        try:
            self._take_lock()
        except BackendError as e:
            with self._mu:
                self.state = "stopped"
                self.last_error = e.message
            raise
        t0 = time.time()
        try:
            proc = self._spawn()
        except OSError as e:
            self._fail_start(502, "backend_start_failed", "cannot spawn %s: %s" % (self.cmd[0], e))
        with self._mu:
            self.proc = proc
            self.gen += 1
            self.started_at = t0
        self.write_state()
        log("starting backend pid %d: %s --addr 127.0.0.1:%d"
            % (proc.pid, " ".join(self.cmd), self.a.backend_port))
        deadline = t0 + self.a.start_timeout_seconds
        while True:
            if self.shutting_down:
                self._fail_start(503, "shutting_down", "launcher is shutting down")
            rc = proc.poll()
            if rc is not None:
                self._fail_start(502, "backend_start_failed",
                                 "backend exited during startup (code %s); last log lines:\n%s"
                                 % (rc, self.tail_log()))
            if self._health_ok():
                break
            if time.time() > deadline:
                self._fail_start(502, "backend_start_failed",
                                 "backend not healthy after %ss; last log lines:\n%s"
                                 % (self.a.start_timeout_seconds, self.tail_log()))
            time.sleep(HEALTH_POLL)
        self._apply_toggles()
        with self._mu:
            self.load_seconds = round(time.time() - t0, 1)
            self.state = "ready"
            self.last_error = None
        log("backend ready pid %d, load %.1fs" % (proc.pid, time.time() - t0))

    def _ensure_locked(self, seq0, start):
        proc = self.proc
        if proc is not None and proc.poll() is None and self.state == "ready":
            return
        if proc is not None and proc.poll() is not None:
            log("backend found dead (code %s)" % proc.poll())
            self._cleanup()
        if not start:
            raise BackendError(503, "backend_stopped", "backend is not running")
        if self.fail_seq != seq0:
            raise self.fail_exc
        if self.shutting_down:
            raise BackendError(503, "shutting_down", "launcher is shutting down")
        try:
            self._start_locked()
        except BackendError as e:
            self.fail_exc = e
            self.fail_seq += 1
            raise

    def acquire_request(self, start=True):
        seq0 = self.fail_seq
        with self.lifecycle:
            self._ensure_locked(seq0, start)
            with self._mu:
                self.active += 1
                self.last_activity = time.time()

    def release_request(self):
        with self._mu:
            self.active = max(0, self.active - 1)
            self.last_activity = time.time()

    # ---- backend-side MCP
    def _reset_mcp(self, only):
        with self._mcp_lock:
            if only is None or self._mcp is only:
                self._mcp = None

    def backend_mcp(self):
        with self._mcp_lock:
            if self._mcp is None or self._mcp_gen != self.gen:
                c = McpClient("127.0.0.1", self.a.backend_port)
                c.initialize()
                self._mcp = c
                self._mcp_gen = self.gen
            return self._mcp

    def backend_request(self, method, params):
        for attempt in (0, 1):
            c = self.backend_mcp()
            try:
                return c.request(method, params)
            except McpHttpError as e:
                if e.status in (400, 404) and attempt == 0:
                    log("backend MCP session rejected (%s); re-creating" % e.status)
                    self._reset_mcp(c)
                    continue
                raise

    # ---- toggles
    def load_toggles(self):
        d = read_json(self.toggles_file)
        return d if isinstance(d, dict) else {}

    def save_toggle(self, name, value):
        d = self.load_toggles()
        d[name] = value
        try:
            write_json_atomic(self.toggles_file, d)
        except OSError as e:
            log("cannot persist toggle: %s" % e)

    def _apply_toggles(self):
        toggles = self.load_toggles()
        if not toggles:
            return
        self.probe_done.wait(5)
        tool = None
        for t in (self.mcp_data or {}).get("tools", []):
            if t.get("name") == "toggle":
                tool = t
        props = ((tool or {}).get("inputSchema") or {}).get("properties") or {}
        if tool is None or "name" not in props or "value" not in props:
            log("cannot re-apply toggles %s: no usable `toggle` schema in cached tools/list" % toggles)
            return
        allowed = (props["name"] or {}).get("enum")
        for name, val in toggles.items():
            if allowed and name not in allowed:
                log("skip toggle %s: not in schema enum" % name)
                continue
            try:
                m = self.backend_request("tools/call", {"name": "toggle",
                                                        "arguments": {"name": name, "value": val}})
                bad = "error" in m or (m.get("result") or {}).get("isError")
                log("re-applied toggle %s=%s%s" % (name, val, " (backend reported an error)" if bad else ""))
            except Exception as e:
                log("re-applying toggle %s failed: %r" % (name, e))

    # ---- MCP probe (mock backend)
    def _strip_flags(self, cmd, flags):
        out, skip = [], False
        for t in cmd:
            if skip:
                skip = False
                continue
            if t in flags:
                skip = True
                continue
            if any(t.startswith(f + "=") for f in flags):
                continue
            out.append(t)
        return out

    def probe_mcp(self):
        try:
            self.mcp_data = read_json(self.cache_file) if os.path.exists(self.cache_file) else None
            if self.mcp_data:
                log("MCP cache loaded (%d tools)" % len(self.mcp_data.get("tools", [])))
            port = self.a.backend_port + 1
            cmd = self._strip_flags(self.cmd, ("--backend", "--addr")) + [
                "--backend", "mock", "--addr", "127.0.0.1:%d" % port]
            logf = open(os.path.join(self.state_dir, "mcp_probe.log"), "wb")
            try:
                proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=logf,
                                        stderr=subprocess.STDOUT, start_new_session=True)
            finally:
                logf.close()
            self.probe_proc = proc
            try:
                deadline = time.time() + 60
                while True:
                    if proc.poll() is not None:
                        raise RuntimeError("mock backend exited with code %s" % proc.poll())
                    if self.shutting_down:
                        raise RuntimeError("shutting down")
                    try:
                        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
                        conn.request("GET", "/health")
                        r = conn.getresponse()
                        r.read()
                        conn.close()
                        if r.status == 200:
                            break
                    except Exception:
                        pass
                    if time.time() > deadline:
                        raise RuntimeError("mock backend not healthy in 60s")
                    time.sleep(0.25)
                c = McpClient("127.0.0.1", port)
                init = c.initialize()
                tools = c.list_tools()
                data = {"initialize": init, "tools": tools, "saved_at": int(time.time())}
                write_json_atomic(self.cache_file, data)
                self.mcp_data = data
                log("MCP probe ok: %d backend tools cached" % len(tools))
            finally:
                killpg(proc.pid, signal.SIGKILL)
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
                self.probe_proc = None
        except Exception as e:
            log("MCP probe failed: %r (%s)" % (e, "using cache" if self.mcp_data else "no cache, gateway tools only"))
        finally:
            self.probe_done.set()

    # ---- crash recovery / shutdown
    def recover_previous(self):
        prev = read_json(self.state_file)
        if not isinstance(prev, dict):
            return
        lpid, bpid = prev.get("launcher_pid"), prev.get("backend_pid")
        if lpid and lpid != os.getpid() and pid_alive(lpid) and "tachyon_ondemand" in pid_cmdline(lpid):
            log("previous launcher pid %s is still running; not touching its backend" % lpid)
            return
        if isinstance(bpid, int) and pid_alive(bpid):
            cl = pid_cmdline(bpid)
            marker = self.cmd[0]
            if os.path.basename(marker).startswith("python") and len(self.cmd) > 1 \
                    and not self.cmd[1].startswith("-"):
                marker = self.cmd[1]   # interpreter shims re-exec under another path; match the script
            marker_ok = marker in cl
            if marker_ok:
                log("terminating orphan backend pid %d from previous launcher" % bpid)
                killpg(bpid, signal.SIGTERM)
                deadline = time.time() + STOP_GRACE
                while pid_alive(bpid) and time.time() < deadline:
                    time.sleep(0.2)
                if pid_alive(bpid):
                    killpg(bpid, signal.SIGKILL)
                    time.sleep(0.5)
            else:
                log("previous backend pid %d no longer matches the backend command; leaving it" % bpid)
        if prev.get("lock_owned") and os.path.isdir(self.a.lock):
            try:
                os.rmdir(self.a.lock)
                log("removed stale model lock %s left by previous launcher" % self.a.lock)
            except OSError as e:
                log("cannot remove stale lock: %s" % e)
        self.write_state()

    def shutdown(self):
        self.shutting_down = True
        self.stop_event.set()
        pp = self.probe_proc
        if pp is not None:
            killpg(pp.pid, signal.SIGKILL)
        got = self.lifecycle.acquire(timeout=30)
        try:
            if self.proc is not None:
                self._stop_locked("launcher shutdown")
            else:
                self._release_lock()
            self.write_state()
        finally:
            if got:
                self.lifecycle.release()


# --------------------------------------------------------------------------- MCP gateway

GATEWAY_TOOLS = [
    {"name": "tachyon_status",
     "description": "Status of the on-demand launcher: backend state (stopped|starting|ready|stopping), pid, uptime, idle time, active requests. Does not load the model.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "tachyon_unload",
     "description": "Stop the model backend now and release the model lock. Idempotent; the next generation request starts it again.",
     "inputSchema": {"type": "object", "properties": {}}},
]


def text_result(obj_or_text, is_error=False):
    text = obj_or_text if isinstance(obj_or_text, str) else json.dumps(obj_or_text)
    return {"content": [{"type": "text", "text": text}], "isError": bool(is_error)}


class Gateway(object):
    def __init__(self, L):
        self.L = L
        self.sessions = set()

    def _data(self):
        if self.L.mcp_data is None:
            self.L.probe_done.wait(60)
        return self.L.mcp_data or {}

    def handle(self, msg):
        """Returns (response_or_None, extra_headers)."""
        if not isinstance(msg, dict) or "method" not in msg:
            return None, {}
        method = msg["method"]
        rid = msg.get("id")
        if "id" not in msg or method.startswith("notifications/"):
            return None, {}
        params = msg.get("params") or {}
        hdrs = {}
        try:
            if method == "initialize":
                result = self._initialize(params)
                sid = uuid.uuid4().hex
                self.sessions.add(sid)
                hdrs["Mcp-Session-Id"] = sid
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": list(self._data().get("tools") or []) + GATEWAY_TOOLS}
            elif method == "tools/call":
                result = self._tools_call(params)
                if isinstance(result, dict) and ("__rpc_error__" in result):
                    return {"jsonrpc": "2.0", "id": rid, "error": result["__rpc_error__"]}, hdrs
            else:
                return {"jsonrpc": "2.0", "id": rid,
                        "error": {"code": -32601, "message": "method not found: %s" % method}}, hdrs
        except Exception as e:
            log("gateway error on %s: %r" % (method, e))
            return {"jsonrpc": "2.0", "id": rid,
                    "error": {"code": -32603, "message": "internal error: %s" % e}}, hdrs
        return {"jsonrpc": "2.0", "id": rid, "result": result}, hdrs

    def _initialize(self, params):
        cached = (self._data().get("initialize") or {})
        cpv = cached.get("protocolVersion")
        want = params.get("protocolVersion")
        known = set(KNOWN_PROTOCOLS)
        if cpv:
            known.add(cpv)
        pv = want if want in known else (cpv or DEFAULT_PROTOCOL)
        res = {"protocolVersion": pv, "capabilities": {"tools": {}},
               "serverInfo": {"name": "tachyon-ondemand", "version": "1"}}
        if cached.get("instructions"):
            res["instructions"] = cached["instructions"]
        return res

    def _tools_call(self, params):
        name = params.get("name")
        args = params.get("arguments") or {}
        L = self.L
        if name == "tachyon_status":
            return text_result(L.status())
        if name == "tachyon_unload":
            stopped = L.unload()
            return text_result({"stopped": stopped, "state": L.status()["state"]})
        try:
            L.acquire_request()
        except BackendError as e:
            return text_result(e.message, True)
        try:
            msg = L.backend_request("tools/call", params)
        except Exception as e:
            log("forward tools/call %s failed: %r" % (name, e))
            return text_result("backend call failed: %s" % e, True)
        finally:
            L.release_request()
        if "error" in msg:
            return {"__rpc_error__": msg["error"]}
        result = msg.get("result") or {}
        if (name == "toggle" and isinstance(args, dict) and args.get("name") == "ablation"
                and isinstance(args.get("value"), bool) and not result.get("isError")):
            L.save_toggle("ablation", args["value"])
        return result


# --------------------------------------------------------------------------- HTTP

class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128

    def handle_error(self, request, client_address):
        et = sys.exc_info()[0]
        if et is not None and issubclass(et, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)):
            return
        log("unhandled error from %s: %r" % (client_address[0], sys.exc_info()[1]))


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    L = None
    G = None

    def log_message(self, fmt, *args):
        pass

    # -- helpers
    def read_body(self):
        te = (self.headers.get("Transfer-Encoding") or "").lower()
        if "chunked" in te:
            out = []
            while True:
                size = int((self.rfile.readline().split(b";")[0].strip() or b"0"), 16)
                if size == 0:
                    while self.rfile.readline().strip():
                        pass
                    break
                out.append(self.rfile.read(size))
                self.rfile.readline()
            return b"".join(out)
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n else b""

    def send_bytes(self, status, data, ctype="application/json", headers=None):
        self.send_response(status)
        if data or status not in (202, 204):
            self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if data and self.command != "HEAD":
            self.wfile.write(data)

    def send_json(self, status, obj, headers=None):
        self.send_bytes(status, json.dumps(obj).encode("utf-8"), headers=headers)

    def send_error_json(self, status, message, code, typ="server_error"):
        self.send_json(status, err_obj(message, code, typ))

    # -- dispatch
    def handle_any(self):
        try:
            body = self.read_body()
            path = urllib.parse.urlsplit(self.path).path
            self.route(self.command, path, body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True
        except Exception as e:
            log("request %s %s failed: %r" % (self.command, self.path, e))
            self.close_connection = True
            try:
                self.send_error_json(500, "internal launcher error: %s" % e, "launcher_error")
            except Exception:
                pass

    do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = do_OPTIONS = do_HEAD = handle_any

    def model_obj(self, mid):
        return {"id": mid, "object": "model", "created": self.L.created, "owned_by": "tachyon"}

    def route(self, method, path, body):
        L = self.L
        if path == "/mcp" or path == "/mcp/":
            return self.mcp(method, body)
        if method == "GET":
            if path in ("/health", "/status"):
                return self.send_json(200, L.status())
            if path in ("/v1/models", "/v1/models/"):
                return self.send_json(200, {"object": "list", "data": [self.model_obj(m) for m in L.models]})
            if path.startswith("/v1/models/"):
                mid = urllib.parse.unquote(path[len("/v1/models/"):])
                if mid in L.models:
                    return self.send_json(200, self.model_obj(mid))
                return self.send_error_json(404, "The model '%s' does not exist" % mid,
                                            "model_not_found", "invalid_request_error")
        start = path.startswith("/v1/") or path.rstrip("/").endswith(GENERATION_SUFFIX)
        self.forward(method, body, start)

    # -- reverse proxy
    def forward(self, method, body, start):
        L = self.L
        try:
            L.acquire_request(start=start)
        except BackendError as e:
            return self.send_error_json(e.status, e.message, e.code)
        conn = None
        gpu_fault = False
        try:
            conn = http.client.HTTPConnection("127.0.0.1", L.a.backend_port, timeout=3600)
            headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
            try:
                conn.request(method, self.path, body=body or None, headers=headers)
                resp = conn.getresponse()
            except (OSError, http.client.HTTPException) as e:
                log("forward error %s %s: %r" % (method, self.path, e))
                return self.send_error_json(502, "backend request failed: %s" % e, "backend_unavailable")
            self.send_response(resp.status)
            for k, v in resp.getheaders():
                if k.lower() not in HOP:
                    self.send_header(k, v)
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            if method == "HEAD":
                return
            tail = b""
            while True:
                try:
                    chunk = resp.read1(65536)
                except (OSError, http.client.HTTPException) as e:
                    log("upstream read error %s %s: %r" % (method, self.path, e))
                    break
                if not chunk:
                    break
                if not gpu_fault and GPU_FAULT in tail + chunk:
                    gpu_fault = True
                tail = chunk[-len(GPU_FAULT):]
                try:
                    self.wfile.write(chunk)
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    break   # client went away; closing upstream below aborts the generation
        finally:
            if conn is not None:
                conn.close()
            L.release_request()
            if gpu_fault:
                L.flag_gpu_fault()

    # -- MCP gateway endpoint
    def mcp(self, method, body):
        if method == "GET":
            return self.send_bytes(405, b"", headers={"Allow": "POST, DELETE"})
        if method == "DELETE":
            sid = self.headers.get("Mcp-Session-Id")
            if sid:
                self.G.sessions.discard(sid)
            return self.send_bytes(200, b"")
        if method != "POST":
            return self.send_bytes(405, b"", headers={"Allow": "POST, DELETE"})
        try:
            msg = json.loads(body.decode("utf-8"))
        except ValueError:
            return self.send_json(400, {"jsonrpc": "2.0", "id": None,
                                        "error": {"code": -32700, "message": "parse error"}})
        hdrs = {}
        if isinstance(msg, list):
            outs = []
            for m in msg:
                r, h = self.G.handle(m)
                hdrs.update(h)
                if r is not None:
                    outs.append(r)
            out = outs or None
        else:
            out, hdrs = self.G.handle(msg)
        if out is None:
            return self.send_bytes(202, b"")
        self.send_json(200, out, headers=hdrs)


# --------------------------------------------------------------------------- main

def parse_args(argv):
    if "--" in argv:
        i = argv.index("--")
        own, cmd = argv[:i], argv[i + 1:]
    else:
        own, cmd = argv, []
    ap = argparse.ArgumentParser(description="On-demand launcher for tachyon-cli serve")
    ap.add_argument("--listen", default="127.0.0.1:9010")
    ap.add_argument("--backend-port", type=int, default=9011)
    ap.add_argument("--idle-seconds", type=float, default=900)
    ap.add_argument("--lock", default="/tmp/tachyon-qwen4.lock")
    ap.add_argument("--lock-wait-seconds", type=float, default=30)
    ap.add_argument("--start-timeout-seconds", type=float, default=600)
    ap.add_argument("--min-available-gb", type=float, default=22,
                    help="memory the backend needs; below this much free+inactive memory the "
                         "launcher refuses to start it, unless --swap-reserve-gb allows swapping (0 disables)")
    ap.add_argument("--swap-reserve-gb", type=float, default=None,
                    help="start below --min-available-gb anyway, pushing other processes to swap, "
                         "while the swap volume keeps this many GB free after the deficit (unset: never)")
    ap.add_argument("--nice", action="store_true",
                    help="run the backend with --nice, never start it into swap (ignores --swap-reserve-gb), "
                         "and unload it when it is idle under memory pressure")
    ap.add_argument("--nice-unload-seconds", type=float, default=30,
                    help="with --nice: how long memory pressure must last while idle before the unload")
    ap.add_argument("--nice-headroom-gb", type=float, default=6,
                    help="with --nice: free memory to leave to the rest of the system on top of "
                         "--min-available-gb before starting the backend")
    ap.add_argument("--state-dir", default="~/.local/state/tachyon-ondemand")
    ap.add_argument("--keep-logs", type=int, default=20,
                    help="rotated backend.<start time>.log files to keep")
    ap.add_argument("--keep-logs-mb", type=float, default=2048,
                    help="size bound for the rotated backend logs together (the newest is always kept)")
    ap.add_argument("--models", default="qwen4-35b,qwen4-35b-abliterated")
    a = ap.parse_args(own)
    if not cmd:
        ap.error("backend command required after `--`")
    a.state_dir = os.path.abspath(os.path.expanduser(a.state_dir))
    return a, cmd


def main(argv=None):
    a, cmd = parse_args(sys.argv[1:] if argv is None else argv)
    os.makedirs(a.state_dir, exist_ok=True)
    host, port = a.listen.rsplit(":", 1)
    L = Launcher(a, cmd)
    Handler.L = L
    Handler.G = Gateway(L)
    try:
        server = Server((host, int(port)), Handler)
    except OSError as e:
        log("cannot listen on %s: %s" % (a.listen, e))
        return 1

    def on_signal(signum, frame):
        log("signal %d received, shutting down" % signum)
        L.stop_event.set()

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    L.recover_previous()
    L.write_state()
    log("listening on %s, backend 127.0.0.1:%d, idle %ss, lock %s, state %s"
        % (a.listen, a.backend_port, a.idle_seconds, a.lock, a.state_dir))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    threading.Thread(target=L.probe_mcp, daemon=True).start()
    threading.Thread(target=L.reaper_loop, daemon=True).start()
    while not L.stop_event.wait(0.5):
        pass
    server.shutdown()
    L.shutdown()
    L.write_state()
    log("bye")
    return 0


if __name__ == "__main__":
    sys.exit(main())
