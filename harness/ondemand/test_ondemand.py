import http.client
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
LAUNCHER = os.path.join(HERE, "tachyon_ondemand.py")
FAKE = os.path.join(HERE, "fake_backend.py")
# The memory guard reads macOS vm_stat; without it the launcher starts unguarded.
MACOS_MEMORY = shutil.which("vm_stat") is not None
needs_vm_stat = unittest.skipUnless(MACOS_MEMORY, "the memory guard reads macOS vm_stat")


def free_ports():
    """listen port, backend port (+1 used by the mock probe)."""
    while True:
        socks = []
        try:
            s = socket.socket()
            s.bind(("127.0.0.1", 0))
            socks.append(s)
            base = s.getsockname()[1]
            ports = [base]
            ok = True
            for p in (base + 1, base + 2):
                t = socket.socket()
                try:
                    t.bind(("127.0.0.1", p))
                except OSError:
                    ok = False
                    break
                socks.append(t)
                ports.append(p)
            if ok:
                return ports[0], ports[1]
        finally:
            for x in socks:
                x.close()


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


class Base(unittest.TestCase):
    idle = 900
    lock_wait = 5
    min_gb = 0
    swap_reserve = None
    extra = []

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="ondemand-test-")
        self.lock = os.path.join(self.tmp, "model.lock")
        self.pidfile = os.path.join(self.tmp, "backend.pid")
        self.togglelog = os.path.join(self.tmp, "toggles.log")
        self.port, self.bport = free_ports()
        self.nicefile = os.path.join(self.tmp, "nice.json")
        self.argsfile = os.path.join(self.tmp, "args.json")
        env = dict(os.environ, FAKE_PID_FILE=self.pidfile, FAKE_TOGGLE_LOG=self.togglelog,
                   FAKE_NICE_FILE=self.nicefile, FAKE_ARGS_FILE=self.argsfile)
        self.errlog = open(os.path.join(self.tmp, "launcher.err"), "wb")
        self.env = env
        self.proc = self.spawn()
        self.addCleanup(self.cleanup)
        self.wait_for(lambda: self.get("/status")[0] == 200, 10, "launcher up")

    def spawn(self):
        swap = [] if self.swap_reserve is None else ["--swap-reserve-gb", str(self.swap_reserve)]
        return subprocess.Popen(
            [sys.executable, LAUNCHER, "--listen", "127.0.0.1:%d" % self.port,
             "--backend-port", str(self.bport), "--idle-seconds", str(self.idle),
             "--lock", self.lock, "--lock-wait-seconds", str(self.lock_wait),
             "--min-available-gb", str(self.min_gb)] + swap + list(self.extra) +
            ["--state-dir", os.path.join(self.tmp, "state"),
             "--", sys.executable, FAKE, "serve", "--ablation", "x", "--mcp-control"],
            env=self.env, stdout=self.errlog, stderr=subprocess.STDOUT)

    def cleanup(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        pid = self.backend_pid()
        if pid and alive(pid):
            os.kill(pid, signal.SIGKILL)
        self.errlog.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def wait_for(self, fn, timeout, what):
        end = time.time() + timeout
        while time.time() < end:
            try:
                if fn():
                    return
            except Exception:
                pass
            time.sleep(0.1)
        self.fail("timeout waiting for " + what + "\n" + self.launcher_log())

    def launcher_log(self):
        try:
            with open(os.path.join(self.tmp, "launcher.err")) as f:
                return f.read()
        except OSError:
            return ""

    def backend_pid(self):
        try:
            with open(self.pidfile) as f:
                return int(f.read().strip())
        except (OSError, ValueError):
            return None

    def request(self, method, path, body=None, headers=None, timeout=60):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        h = dict(headers or {})
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            h["Content-Type"] = "application/json"
        c.request(method, path, body=data, headers=h)
        r = c.getresponse()
        raw = r.read()
        c.close()
        return r.status, raw, r

    def get(self, path):
        st, raw, _ = self.request("GET", path)
        return st, (json.loads(raw) if raw else None)

    def status(self):
        return self.get("/status")[1]

    def chat(self, stream=False, content="hi"):
        return self.request("POST", "/v1/chat/completions",
                            {"model": "qwen4-35b", "stream": stream,
                             "messages": [{"role": "user", "content": content}]})

    def rpc(self, method, params=None, rid=1, sid=None):
        h = {"Accept": "application/json, text/event-stream"}
        if sid:
            h["Mcp-Session-Id"] = sid
        msg = {"jsonrpc": "2.0", "id": rid, "method": method}
        if params is not None:
            msg["params"] = params
        st, raw, r = self.request("POST", "/mcp", msg, h)
        self.assertEqual(st, 200, raw)
        return json.loads(raw), r

    def tool(self, name, args=None, rid=7):
        m, _ = self.rpc("tools/call", {"name": name, "arguments": args or {}}, rid=rid)
        self.assertEqual(m["id"], rid)
        return m


class TestOnDemand(Base):
    def test_a_static_endpoints_do_not_start_backend(self):
        st, models = self.get("/v1/models")
        self.assertEqual(st, 200)
        self.assertEqual([m["id"] for m in models["data"]], ["qwen4-35b", "qwen4-35b-abliterated"])
        self.assertEqual(models["data"][0]["owned_by"], "tachyon")
        m, r = self.rpc("initialize", {"protocolVersion": "2025-03-26", "capabilities": {},
                                       "clientInfo": {"name": "t", "version": "1"}})
        self.assertEqual(m["result"]["serverInfo"]["name"], "tachyon-ondemand")
        self.assertEqual(m["result"]["protocolVersion"], "2025-03-26")
        sid = r.getheader("Mcp-Session-Id")
        self.assertTrue(sid)
        st, raw, _ = self.request("POST", "/mcp", {"jsonrpc": "2.0", "method": "notifications/initialized"},
                                  {"Mcp-Session-Id": sid})
        self.assertEqual((st, raw), (202, b""))
        m, _ = self.rpc("tools/list", sid=sid, rid=2)
        names = [t["name"] for t in m["result"]["tools"]]
        for n in ("runtime_stats", "toggle", "tachyon_status", "tachyon_unload"):
            self.assertIn(n, names)
        m = self.tool("tachyon_status")
        self.assertEqual(json.loads(m["result"]["content"][0]["text"])["state"], "stopped")
        self.assertEqual(self.request("GET", "/mcp")[0], 405)
        self.assertEqual(self.request("DELETE", "/mcp", headers={"Mcp-Session-Id": sid})[0], 200)
        st = self.status()
        self.assertEqual((st["state"], st["backend_pid"], st["lock_owned"]), ("stopped", None, False))
        self.assertIsNone(self.backend_pid())
        self.assertFalse(os.path.exists(self.lock))

    def test_b_streaming_and_reuse(self):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        c.request("POST", "/v1/chat/completions",
                  body=json.dumps({"stream": True}).encode(), headers={"Content-Type": "application/json"})
        r = c.getresponse()
        self.assertEqual(r.status, 200)
        self.assertIn("text/event-stream", r.getheader("Content-Type"))
        events, times = [], []
        while True:
            line = r.readline()
            if not line:
                break
            line = line.decode().strip()
            if line.startswith("data:"):
                events.append(line[5:].strip())
                times.append(time.time())
        c.close()
        self.assertEqual(events[-1], "[DONE]")
        toks = [json.loads(e)["choices"][0]["delta"]["content"] for e in events[:-1]]
        self.assertEqual(toks, ["tok%d" % i for i in range(5)])
        self.assertGreater(times[-1] - times[0], 0.15, "chunks were buffered, not streamed")
        pid1 = self.backend_pid()
        self.assertTrue(alive(pid1))
        self.assertEqual(self.status()["state"], "ready")
        self.assertTrue(os.path.isdir(self.lock))
        st, raw, _ = self.chat()
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(raw)["pid"], pid1)
        self.assertEqual(self.backend_pid(), pid1)
        self.assertEqual(self.status()["backend_pid"], pid1)

    def test_f_sigterm_stops_backend_and_releases_lock(self):
        self.assertEqual(self.chat()[0], 200)
        pid = self.backend_pid()
        self.assertTrue(alive(pid))
        self.assertTrue(os.path.isdir(self.lock))
        self.proc.send_signal(signal.SIGTERM)
        self.assertEqual(self.proc.wait(30), 0)
        self.wait_for(lambda: not alive(pid), 5, "backend gone")
        self.assertFalse(os.path.exists(self.lock))


    def test_g_crash_recovery_kills_orphan_and_clears_lock(self):
        self.assertEqual(self.chat()[0], 200)
        pid = self.backend_pid()
        self.proc.kill()
        self.proc.wait(10)
        self.assertTrue(alive(pid))
        self.assertTrue(os.path.isdir(self.lock))
        self.proc = self.spawn()
        self.wait_for(lambda: self.get("/status")[0] == 200, 10, "launcher restarted")
        self.wait_for(lambda: not alive(pid), 20, "orphan backend terminated")
        self.assertFalse(os.path.exists(self.lock))
        self.assertEqual(self.chat()[0], 200)


class TestStopGrace(unittest.TestCase):
    def test_grace_covers_the_prefix_snapshot_flush(self):
        sys.path.insert(0, HERE)
        import tachyon_ondemand
        # The backend writes ~1.1 GB of prefix snapshot on SIGTERM.
        self.assertGreaterEqual(tachyon_ondemand.STOP_GRACE, 45.0)


class TestIdle(Base):
    idle = 2

    def test_c_idle_unload(self):
        self.assertEqual(self.chat()[0], 200)
        pid = self.backend_pid()
        self.assertTrue(os.path.isdir(self.lock))
        self.wait_for(lambda: self.status()["state"] == "stopped", 15, "idle unload")
        self.wait_for(lambda: not alive(pid), 5, "backend killed")
        self.assertFalse(os.path.exists(self.lock))
        self.assertFalse(self.status()["lock_owned"])
        # and it comes back on demand with a new pid
        self.assertEqual(self.chat()[0], 200)
        self.assertNotEqual(self.backend_pid(), pid)


class TestNice(Base):
    extra = ["--nice", "--nice-unload-seconds", "1"]

    def set_nice(self, level, reasons):
        with open(self.nicefile, "w") as f:
            json.dump({"enabled": True, "level": level, "reasons": reasons}, f)

    def test_l_nice_passes_the_flag_and_unloads_under_pressure_when_idle(self):
        self.set_nice("normal", "-")
        self.assertEqual(self.chat()[0], 200)
        pid = self.backend_pid()
        self.wait_for(lambda: os.path.exists(self.argsfile), 10, "backend polled for /nice")
        with open(self.argsfile) as f:
            self.assertIn("--nice", json.load(f))
        self.set_nice("ease", "gpu")
        time.sleep(4)
        self.assertEqual(self.status()["state"], "ready", "a responsiveness signal never unloads")
        self.set_nice("shed", "footprint")
        time.sleep(4)
        self.assertEqual(self.status()["state"], "ready", "our own footprint alone never unloads")
        self.set_nice("shed", "pressure+gpu")
        self.wait_for(lambda: self.status()["state"] == "stopped", 15, "nice unload")
        self.wait_for(lambda: not alive(pid), 5, "backend killed")
        self.assertFalse(os.path.exists(self.lock))
        self.assertIn("nice", self.launcher_log())


@needs_vm_stat
class TestNiceHeadroom(Base):
    min_gb = 1
    swap_reserve = -1e9
    extra = ["--nice", "--nice-headroom-gb", "1e6"]

    def test_m_nice_needs_headroom_and_never_starts_into_swap(self):
        st, raw, _ = self.chat()
        self.assertEqual(st, 503)
        self.assertEqual(json.loads(raw)["error"]["code"], "insufficient_memory")
        self.assertIsNone(self.backend_pid())
        self.assertFalse(os.path.isdir(self.lock))


@needs_vm_stat
class TestMemoryGuard(Base):
    min_gb = 1e6

    def test_h_refuses_to_start_without_memory(self):
        st, raw, _ = self.chat()
        self.assertEqual(st, 503)
        err = json.loads(raw)["error"]
        self.assertEqual(err["code"], "insufficient_memory")
        self.assertIn("GB available", err["message"])
        self.assertIsNone(self.backend_pid())
        self.assertFalse(os.path.isdir(self.lock), "no lock taken when refusing")
        self.assertEqual(self.status()["state"], "stopped")


class TestGpuFault(Base):
    def test_k_gpu_fault_unloads_the_backend(self):
        self.assertEqual(self.chat()[0], 200)
        pid = self.backend_pid()
        st, raw, _ = self.chat(content="GPU_POISON")
        self.assertEqual(st, 500)
        self.assertIn(b"kIOGPUCommandBuffer", raw, "the client still sees the backend's error")
        self.wait_for(lambda: self.status()["state"] == "stopped", 10, "poisoned backend unloaded")
        self.assertFalse(alive(pid))
        self.assertIn("GPU", self.status()["last_error"])
        self.assertFalse(os.path.isdir(self.lock))
        # the next request gets a fresh process
        self.assertEqual(self.chat()[0], 200)
        self.assertNotEqual(self.backend_pid(), pid)


@needs_vm_stat
class TestSwapReserveRefuses(Base):
    # 1e6 GB short: the deficit cannot fit on any disk above a 1 GB reserve.
    min_gb = 1e6
    swap_reserve = 1

    def test_i_refuses_when_swap_would_eat_the_disk(self):
        st, raw, _ = self.chat()
        self.assertEqual(st, 503)
        err = json.loads(raw)["error"]
        self.assertEqual(err["code"], "insufficient_memory")
        self.assertIn("to swap would leave", err["message"])
        self.assertIsNone(self.backend_pid())
        self.assertFalse(os.path.isdir(self.lock), "no lock taken when refusing")


@needs_vm_stat
class TestSwapReserveAllows(Base):
    # A negative reserve admits any deficit: the short-of-memory path starts the backend.
    min_gb = 1e6
    swap_reserve = -1e9

    def test_j_starts_below_need_when_swap_fits(self):
        st, _, _ = self.chat()
        self.assertEqual(st, 200)
        self.assertIsNotNone(self.backend_pid())
        with open(os.path.join(self.tmp, "launcher.err")) as f:
            self.assertIn("go to compression/swap", f.read())


class TestLockBusy(Base):
    lock_wait = 1

    def test_d_lock_held_by_other(self):
        os.mkdir(self.lock)
        t0 = time.time()
        st, raw, _ = self.chat()
        self.assertEqual(st, 503)
        err = json.loads(raw)["error"]
        self.assertEqual(err["code"], "model_busy")
        self.assertEqual(err["type"], "server_error")
        self.assertIn("held by another process", err["message"])
        self.assertGreaterEqual(time.time() - t0, 0.9)
        self.assertIsNone(self.backend_pid())
        self.assertTrue(os.path.isdir(self.lock), "must not remove a lock we do not own")
        self.assertEqual(self.status()["state"], "stopped")
        # MCP tool call reports isError, not a protocol error
        m = self.tool("runtime_stats")
        self.assertTrue(m["result"]["isError"])
        self.assertIn("held by another", m["result"]["content"][0]["text"])
        # once the lock is freed, requests work
        os.rmdir(self.lock)
        self.assertEqual(self.chat()[0], 200)


class TestToggle(Base):
    def toggles_logged(self):
        try:
            with open(self.togglelog) as f:
                return [json.loads(l) for l in f if l.strip()]
        except OSError:
            return []

    def test_e_toggle_persisted_and_reapplied(self):
        m = self.tool("toggle", {"name": "ablation", "value": True}, rid=42)
        self.assertEqual(m["id"], 42)
        self.assertFalse(m["result"]["isError"])
        self.assertEqual(self.status()["state"], "ready")
        pid1 = self.backend_pid()
        self.assertEqual(self.toggles_logged(), [{"name": "ablation", "value": True}])
        with open(os.path.join(self.tmp, "state", "toggles.json")) as f:
            self.assertEqual(json.load(f), {"ablation": True})
        m = self.tool("tachyon_unload")
        self.assertFalse(m["result"]["isError"])
        self.assertEqual(self.status()["state"], "stopped")
        self.wait_for(lambda: not alive(pid1), 5, "backend gone")
        self.assertFalse(os.path.exists(self.lock))
        # idempotent
        self.assertFalse(self.tool("tachyon_unload")["result"]["isError"])
        m = self.tool("runtime_stats", rid=43)
        self.assertEqual(m["id"], 43)
        self.assertFalse(m["result"]["isError"])
        self.assertNotEqual(self.backend_pid(), pid1)
        self.assertEqual(self.toggles_logged(), [{"name": "ablation", "value": True}] * 2,
                         "toggle must be re-applied after restart")


class TestLogRotation(unittest.TestCase):
    def test_rotation_keeps_the_newest_and_bounds_the_total(self):
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import argparse
        import tachyon_ondemand as m

        d = tempfile.mkdtemp()
        try:
            L = object.__new__(m.Launcher)
            L.state_dir = d
            L.backend_log = os.path.join(d, "backend.log")
            L.a = argparse.Namespace(keep_logs=3, keep_logs_mb=1)
            for i in range(6):
                with open(L.backend_log, "w") as f:
                    f.write("run %d" % i)
                os.utime(L.backend_log, (1_700_000_000 + i, 1_700_000_000 + i))
                L.rotate_backend_log()
            names = sorted(n for n in os.listdir(d) if n.startswith("backend."))
            self.assertEqual(len(names), 3)
            self.assertFalse(os.path.exists(L.backend_log))
            with open(os.path.join(d, names[-1])) as f:
                self.assertEqual(f.read(), "run 5")
            L.a.keep_logs_mb = 0
            L.rotate_backend_log()
            self.assertEqual(len([n for n in os.listdir(d) if n.startswith("backend.")]), 1)
        finally:
            shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
