"""Protocol and scoring tests for the real-model runner.

The HTTP server here is a fixture: it proves the runner speaks the harness
protocol and computes its scores, not that a model is good. The harness gate
stays false because the fixture backend has no checkpoint hash.

Run: python3 -m unittest discover -s harness/quality/tests -p 'test_*.py' -v
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# A test never looks at the host's real model lock or at what else runs on it:
# every subprocess below inherits a lock of its own and no process matches.
os.environ["GUARD_LOCK_DIR"] = os.path.join(
    tempfile.mkdtemp(prefix="guardtest-"), "lock")
os.environ["GUARD_PROC_NAMES"] = ""
os.environ["GUARD_PY_MODULE"] = "guardtest_none"

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "runner.py"
QWEN4_DIR = ROOT / "fixtures" / "checkpoints" / "qwen4"
ZAYA_DIR = ROOT / "fixtures" / "checkpoints" / "zaya"
ARCHITECTURE_RS = ROOT.parents[1] / "rust" / "tachyon-core" / "src" / "architecture.rs"
EXPECTED_KLD = (0.005299302557107904, 0.0019609550614103684)

_spec = importlib.util.spec_from_file_location("quality_runner", RUNNER)
runner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runner)
families = runner.families


def _answer(prompt: str) -> str:
    match = re.search(r"Question: What is the secret code for ([A-Z]+)\?", prompt)
    if match:
        found = re.search(rf"The secret code for {match.group(1)} is ([A-Z]+)\.", prompt)
        return found.group(1) if found else "UNKNOWN"
    match = re.search(r"Question: List both secret codes for ([A-Z]+)\.", prompt)
    if match:
        found = re.search(
            rf"The secret codes for {match.group(1)} are ([A-Z]+) and ([A-Z]+)\.",
            prompt,
        )
        return " and ".join(found.groups()) if found else "UNKNOWN"
    if "final value of x4" in prompt:
        found = re.search(r"x0 = ([A-Z]+)\.", prompt)
        return found.group(1) if found else "UNKNOWN"
    match = re.search(r"the ([a-z]+) observatory completed", prompt)
    if match:
        found = re.search(rf"observatory was completed in (\d{{4}})\.", prompt)
        return found.group(1) if found else "UNKNOWN"
    # A model that does not stop after its answer starts the next example.
    return "#### 42\n\nQuestion: made up\nAnswer: #### 7"


def _truncate(text: str, stop) -> str:
    for marker in stop or []:
        cut = text.find(marker)
        if cut >= 0:
            text = text[:cut]
    return text


class FakeModel(BaseHTTPRequestHandler):
    role = "candidate"
    prompt_tokens = 4096
    payloads: list = []

    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path.endswith("/v1/models"):
            body = {"data": [{"id": "fixture-model"}]}
        else:
            body = {"ok": True}
        self._json(body)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length))
        type(self).payloads.append(payload)
        if payload.get("stream"):
            self._stream(payload)
            return
        if "logprobs" in payload:
            self._logprobs(payload)
            return
        self._json({
            "choices": [{"index": 0, "text": _truncate(
                _answer(payload.get("prompt", "")), payload.get("stop"))}],
            "usage": {"prompt_tokens": 32, "completion_tokens": 3},
        })

    def _json(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _logprobs(self, payload):
        positions = int(payload.get("max_tokens", 1))
        tokens = ["A"] * positions
        if self.role == "reference":
            maps = [
                {"A": -0.1, "B": -2.0, "C": -3.0},
                {"A": -0.3, "B": -1.4, "C": -3.0},
            ]
        elif self.role == "odd":
            # Position 0 shares no top-k token with the reference; position 1
            # picks another token, so the greedy streams diverge there.
            maps = [
                {"X": -0.1, "Y": -2.0},
                {"A": -0.25, "B": -1.5, "C": -3.0},
            ]
            tokens[1:2] = ["B"]
        else:
            maps = [
                {"A": -0.2, "B": -1.8, "C": -3.0},
                {"A": -0.25, "B": -1.5, "C": -3.0},
            ]
        body = {
            "choices": [{
                "index": 0,
                "text": "AA",
                "logprobs": {
                    "tokens": tokens,
                    "token_logprobs": [-0.1] * positions,
                    "top_logprobs": [maps[i % 2] for i in range(positions)],
                    "text_offset": [0] * positions,
                },
            }],
            "usage": {"prompt_tokens": self.prompt_tokens,
                      "completion_tokens": positions},
        }
        self._json(body)

    def _stream(self, payload):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for index in range(int(payload.get("max_tokens", 1))):
            frame = {
                "choices": [{"index": 0, "delta": {"content": f"t{index}"}}],
            }
            self.wfile.write(f"data: {json.dumps(frame)}\n\n".encode())
            self.wfile.flush()
        usage = {"choices": [], "usage": {"completion_tokens": int(payload.get("max_tokens", 1))}}
        self.wfile.write(f"data: {json.dumps(usage)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


def _serve(role: str, prompt_tokens: int = 4096) -> ThreadingHTTPServer:
    handler = type(f"Fake{role}", (FakeModel,),
                   {"role": role, "prompt_tokens": prompt_tokens, "payloads": []})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def _env():
    env = os.environ.copy()
    env.pop("TACHYON_RUN_QWEN4", None)
    return env


class RunnerProtocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.reference = _serve("reference")
        cls.candidate = _serve("candidate")
        cls.odd = _serve("odd")
        cls.short = _serve("candidate", prompt_tokens=4000)
        cls.ref_file = Path(cls.tmp.name) / "ref.json"
        done = subprocess.run(
            [sys.executable, str(RUNNER), "--record-reference", str(cls.ref_file),
             "--reference-url", f"http://127.0.0.1:{cls.reference.server_port}",
             "--contexts", "4096", "--kld-samples", "2", "--seed", "1234",
             "--model-dir", str(QWEN4_DIR)],
            capture_output=True, text=True, env=_env(), timeout=60,
        )
        assert done.returncode == 0, done.stderr

    @classmethod
    def tearDownClass(cls):
        for server in (cls.reference, cls.candidate, cls.odd, cls.short):
            server.shutdown()
        cls.tmp.cleanup()

    def _start(self, *extra, server=None):
        server = server or self.candidate
        return subprocess.Popen(
            [sys.executable, str(RUNNER),
             "--base-url", f"http://127.0.0.1:{server.server_port}",
             "--reference-file", str(self.ref_file),
             "--model-dir", str(QWEN4_DIR),
             "--backend", "fixture", *extra],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, env=_env(),
        )

    def _call(self, proc, message):
        proc.stdin.write(json.dumps(message) + "\n")
        proc.stdin.flush()
        return json.loads(proc.stdout.readline())

    def _finish(self, proc):
        proc.stdin.close()
        proc.wait(timeout=30)
        proc.stdout.close()
        proc.stderr.close()

    def test_reference_file_holds_what_kld_needs(self):
        record = json.loads(self.ref_file.read_text())
        self.assertEqual(record["schema"], "tachyon-kld-reference/2")
        entry = record["contexts"]["4096"]
        self.assertEqual(entry["prompt_tokens"], 4096)
        self.assertEqual(len(entry["positions"]), 2)
        self.assertEqual(len(entry["prompt_sha256"]), 64)

    def test_kld_ruler_task_and_hello(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "gsm8k.jsonl"
            data.write_text("\n".join([
                json.dumps({"prompt": "one plus one", "answer": "#### 2"}),
                json.dumps({"prompt": "six times seven", "answer": "#### 42"}),
            ]) + "\n")
            proc = self._start("--task-data", tmp)
            try:
                ready = self._call(proc, {"type": "hello", "id": 1,
                                          "protocol": "tachyon-quality/1"})
                self.assertEqual(ready["type"], "ready")
                self.assertEqual(ready["model"], "fixture-model")
                self.assertEqual(ready["backend"], "fixture")
                self.assertIsNone(ready["model_sha256"])

                kld = self._call(proc, {"type": "kld", "id": 2,
                                        "context_tokens": 4096, "samples": 2,
                                        "seed": 1234, "stream": "kld:4096"})
                self.assertEqual(kld["type"], "kld")
                self.assertEqual(len(kld["samples"]), 2)
                self.assertEqual((kld["dropped"], kld["diverged_at"]), (0, None))
                self.assertEqual(kld["prompt_tokens"], 4096)
                for got, want in zip(kld["samples"], EXPECTED_KLD):
                    self.assertAlmostEqual(got, want, places=9)

                ruler = self._call(proc, {"type": "ruler", "id": 3,
                                          "context_tokens": 4096,
                                          "tasks": ["niah_single_1", "vt"],
                                          "n": 2, "seed": 1234})
                self.assertEqual(ruler["type"], "ruler")
                self.assertEqual(ruler["scores"], {"niah_single_1": 1.0,
                                                   "vt": 1.0})

                task = self._call(proc, {"type": "task", "id": 4,
                                         "task": "gsm8k", "n": 1, "shots": 1,
                                         "seed": 1234})
                self.assertEqual(task["type"], "task")
                self.assertEqual(task["n"], 1)
                # The fake model goes on with an invented "#### 7" after its
                # answer; the stop sequence must cut it off before scoring.
                self.assertEqual(task["correct"], 1)
                self.assertEqual(task["score"], 1.0)
                sent = [p for p in self.candidate.RequestHandlerClass.payloads
                        if "Answer:" in p.get("prompt", "") and "stop" in p]
                self.assertTrue(sent)
                self.assertEqual(sent[-1]["stop"], runner.FEWSHOT_STOP)

                bye = self._call(proc, {"type": "shutdown", "id": 5})
                self.assertEqual(bye["type"], "bye")
            finally:
                self._finish(proc)

    def test_kld_scores_divergence_and_counts_dropped(self):
        proc = self._start(server=self.odd)
        try:
            reply = self._call(proc, {"type": "kld", "id": 1,
                                      "context_tokens": 4096, "samples": 2,
                                      "seed": 1234})
            self.assertEqual(reply["type"], "kld", reply)
            # Position 0 has no shared top-k support and is counted, not
            # hidden; position 1 is where the greedy tokens differ and is
            # still scored (same prefix), then the sample list ends.
            self.assertEqual(reply["dropped"], 1)
            self.assertEqual(reply["diverged_at"], 1)
            self.assertEqual(len(reply["samples"]), 1)
            self.assertAlmostEqual(reply["samples"][0], EXPECTED_KLD[1], places=9)
            self.assertEqual(reply["requested"], 2)
        finally:
            self._finish(proc)

    def test_kld_refuses_a_different_prompt_token_count(self):
        proc = self._start(server=self.short)
        try:
            reply = self._call(proc, {"type": "kld", "id": 1,
                                      "context_tokens": 4096, "samples": 2,
                                      "seed": 1234})
            self.assertEqual(reply["type"], "error")
            self.assertIn("prompt", reply["message"])
        finally:
            self._finish(proc)

    def test_kld_refuses_a_reference_for_another_seed(self):
        proc = self._start()
        try:
            reply = self._call(proc, {"type": "kld", "id": 1,
                                      "context_tokens": 4096, "samples": 2,
                                      "seed": 99})
            self.assertEqual(reply["type"], "error")
            self.assertIn("seed", reply["message"])
        finally:
            self._finish(proc)

    def test_determinism_repeats_one_request(self):
        proc = self._start()
        try:
            a = self._call(proc, {"type": "determinism", "id": 1,
                                  "context_tokens": 512, "repeats": 3,
                                  "seed": 1234})
            b = self._call(proc, {"type": "determinism", "id": 2,
                                  "context_tokens": 1024, "repeats": 2,
                                  "seed": 1234})
            self.assertEqual(len(a["token_hashes"]), 3)
            self.assertEqual(len(set(a["token_hashes"])), 1)
            self.assertEqual(len(set(b["token_hashes"])), 1)
            one = self._call(proc, {"type": "determinism", "id": 3,
                                    "context_tokens": 512, "repeats": 1})
            self.assertEqual(one["type"], "error")
        finally:
            self._finish(proc)

    def test_hello_refuses_a_kv_quant_the_server_does_not_run(self):
        proc = self._start()
        try:
            bad = self._call(proc, {"type": "hello", "id": 1,
                                    "config": {"kv_quant": "q4"}})
            self.assertEqual(bad["type"], "error")
            self.assertIn("kv_quant", bad["message"])
            good = self._call(proc, {"type": "hello", "id": 2,
                                     "config": {"kv_quant": "q8"}})
            self.assertEqual(good["type"], "ready")
            self.assertEqual(good["kv_quant"], "q8")
        finally:
            self._finish(proc)

    def test_hello_reports_the_family_and_its_defaults(self):
        proc = self._start()
        try:
            ready = self._call(proc, {"type": "hello", "id": 1, "config": {}})
        finally:
            self._finish(proc)
        self.assertEqual(ready["family"], "qwen4")
        self.assertEqual(ready["architectures"], ["Qwen4MoeForConditionalGeneration"])
        self.assertEqual(ready["kv_quant"], "q8")
        self.assertEqual(ready["quant"], "affine-4bit-g64")
        self.assertEqual(ready["max_position_embeddings"], 1048576)

    def test_zaya_defaults_to_no_kv_quant_and_torch_reference(self):
        proc = self._start("--model-dir", str(ZAYA_DIR))
        try:
            ready = self._call(proc, {"type": "hello", "id": 1, "config": {
                "kv_quant": "none", "family": "zaya"}})
            asked_q8 = self._call(proc, {"type": "hello", "id": 2, "config": {
                "kv_quant": "q8"}})
        finally:
            self._finish(proc)
        self.assertEqual(ready["type"], "ready")
        self.assertEqual(ready["family"], "zaya")
        self.assertEqual(ready["kv_quant"], "none")
        self.assertEqual(ready["quant"], "affine-8bit-g64")
        self.assertIn("torch", ready["reference"])
        self.assertEqual(ready["max_position_embeddings"], 131072)
        self.assertEqual(asked_q8["type"], "error")
        self.assertIn("kv_quant", asked_q8["message"])

    def test_hello_refuses_another_family(self):
        proc = self._start("--model-dir", str(ZAYA_DIR))
        try:
            bad = self._call(proc, {"type": "hello", "id": 1,
                                    "config": {"family": "qwen4"}})
        finally:
            self._finish(proc)
        self.assertEqual(bad["type"], "error")
        self.assertIn("family", bad["message"])

    def test_hello_refuses_a_context_the_checkpoint_cannot_hold(self):
        proc = self._start("--model-dir", str(ZAYA_DIR))
        try:
            bad = self._call(proc, {"type": "hello", "id": 1,
                                    "config": {"contexts": [65536, 262144]}})
        finally:
            self._finish(proc)
        self.assertEqual(bad["type"], "error")
        self.assertIn("262144", bad["message"])

    def test_candidate_refuses_a_reference_of_another_family(self):
        proc = self._start("--model-dir", str(ZAYA_DIR))
        try:
            self._call(proc, {"type": "hello", "id": 1, "config": {}})
            reply = self._call(proc, {"type": "kld", "id": 2, "context_tokens": 4096,
                                      "samples": 2, "seed": 1234})
        finally:
            self._finish(proc)
        self.assertEqual(reply["type"], "error")
        self.assertIn("family", reply["message"])

    def test_reference_pass_uses_the_family_dialect(self):
        # ZAYA's reference is the torch backend of tachyon-cli: dialect "tachyon"
        # (logprobs=K); a qwen4 reference is mlx_lm ("mlx": logprobs=true).
        for model_dir, want in ((QWEN4_DIR, "mlx"), (ZAYA_DIR, "tachyon")):
            out = Path(self.tmp.name) / f"ref-{want}.json"
            before = len(self.reference.RequestHandlerClass.payloads)
            done = subprocess.run(
                [sys.executable, str(RUNNER), "--record-reference", str(out),
                 "--reference-url", f"http://127.0.0.1:{self.reference.server_port}",
                 "--contexts", "4096", "--kld-samples", "2",
                 "--model-dir", str(model_dir)],
                capture_output=True, text=True, env=_env(), timeout=60)
            self.assertEqual(done.returncode, 0, done.stderr)
            payload = self.reference.RequestHandlerClass.payloads[before]
            if want == "mlx":
                self.assertIs(payload["logprobs"], True)
                self.assertEqual(payload["top_logprobs"], 5)
            else:
                self.assertEqual(payload["logprobs"], 5)
            self.assertEqual(json.loads(out.read_text())["family"],
                             "zaya" if want == "tachyon" else "qwen4")

    def test_zaya_report_end_to_end(self):
        # The whole zaya path of the release checklist against fixture servers:
        # reference recorded with the tachyon dialect, candidate scored by
        # run.py, the report names the family and its defaults.
        run_py = ROOT / "run.py"
        base = f"http://127.0.0.1:{self.candidate.server_port}"
        with tempfile.TemporaryDirectory() as tmp:
            ref = Path(tmp) / "ref-zaya.json"
            done = subprocess.run(
                [sys.executable, str(RUNNER), "--record-reference", str(ref),
                 "--reference-url", f"http://127.0.0.1:{self.reference.server_port}",
                 "--contexts", "4096", "--kld-samples", "2", "--seed", "1234",
                 "--model-dir", str(ZAYA_DIR)],
                capture_output=True, text=True, env=_env(), timeout=60)
            self.assertEqual(done.returncode, 0, done.stderr)
            Path(tmp, "gsm8k.jsonl").write_text("".join(
                json.dumps({"prompt": f"{i} plus one", "answer": f"#### {i + 1}"})
                + "\n" for i in range(10)))
            out = Path(tmp) / "quality.json"
            cmd = (f"{sys.executable} {RUNNER} --base-url {base} "
                   f"--reference-file {ref} --model-dir {ZAYA_DIR} "
                   f"--backend fixture --task-data {tmp}")
            done = subprocess.run(
                [sys.executable, str(ROOT / "run.py"), "--runner-cmd", cmd,
                 "--family", "zaya", "--contexts", "4096", "--kld-samples", "2",
                 "--ruler-tasks", "vt", "--ruler-n", "1", "--tasks", "gsm8k",
                 "--task-n", "1", "--seed", "1234", "--out", str(out), "--quiet"],
                capture_output=True, text=True, env=_env(), timeout=120)
            self.assertIn(done.returncode, (0, 1), done.stderr)
            report = json.loads(out.read_text())
        self.assertEqual(report["env"]["family"], "zaya")
        self.assertEqual(report["config"]["family"], "zaya")
        self.assertEqual(report["config"]["kv_quant"], "none")
        self.assertEqual(report["config"]["quant"], "affine-8bit-g64")
        self.assertIn("torch", report["kld"]["reference"])
        # A fixture backend has no checkpoint hash: schema evidence, no gate.
        self.assertFalse(report["gate"])

    def test_record_reference_refuses_a_context_over_the_checkpoint_limit(self):
        done = subprocess.run(
            [sys.executable, str(RUNNER), "--record-reference",
             str(Path(self.tmp.name) / "big.json"),
             "--reference-url", f"http://127.0.0.1:{self.reference.server_port}",
             "--contexts", "262144", "--model-dir", str(ZAYA_DIR)],
            capture_output=True, text=True, env=_env(), timeout=60)
        self.assertEqual(done.returncode, 2)
        self.assertIn("max_position_embeddings", done.stderr)

    def test_kld_needs_reference(self):
        proc = subprocess.Popen(
            [sys.executable, str(RUNNER),
             "--base-url", f"http://127.0.0.1:{self.candidate.server_port}",
             "--family", "qwen4"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, env=_env(),
        )
        try:
            self._call(proc, {"type": "hello", "id": 1,
                              "protocol": "tachyon-quality/1"})
            reply = self._call(proc, {"type": "kld", "id": 2,
                                      "context_tokens": 1024, "samples": 2,
                                      "seed": 1})
            self.assertEqual(reply["type"], "error")
            self.assertIn("reference-file", reply["message"])
        finally:
            proc.stdin.close()
            proc.wait(timeout=30)
            proc.stdout.close()

    def test_soak_emits_buckets(self):
        proc = self._start()
        try:
            ready = self._call(proc, {"type": "hello", "id": 1,
                                      "protocol": "tachyon-soak/1"})
            self.assertEqual(ready["type"], "ready")
            proc.stdin.write(json.dumps({
                "type": "soak", "id": 2, "duration_s": 0.3, "warmup_s": 0.0,
                "bucket_s": 0.1, "concurrency": 2, "workload": "queue_batched",
                "max_tokens": 4, "prompt_tokens": 8, "prompt": "hello",
                "temperature": 0.0, "seed": 7,
            }) + "\n")
            proc.stdin.flush()
            buckets = []
            while True:
                message = json.loads(proc.stdout.readline())
                if message["type"] == "done":
                    break
                self.assertEqual(message["type"], "bucket")
                self.assertGreater(message["generated_tokens"], 0)
                self.assertLessEqual(message["itl_ms"]["p50"],
                                     message["itl_ms"]["p95"])
                self.assertLessEqual(message["itl_ms"]["p95"],
                                     message["itl_ms"]["p99"])
                buckets.append(message)
            self.assertEqual(len(buckets), 3)
        finally:
            proc.stdin.close()
            proc.wait(timeout=30)
            proc.stdout.close()
            proc.stderr.close()




class Scoring(unittest.TestCase):
    def test_gsm8k_takes_the_first_answer(self):
        text = "so it is #### 42\n\nQuestion: next\nAnswer: #### 7"
        self.assertEqual(runner.extract_number(text), "42")
        self.assertEqual(runner.extract_number("#### 1,234"), "1234")
        self.assertEqual(runner.extract_number("no marker 5 then 6"), "5")

    def test_ruler_siblings_get_different_prompts(self):
        for family in (("niah_single_1", "niah_single_2", "niah_single_3"),
                       ("niah_multikey_1", "niah_multikey_2", "niah_multikey_3"),
                       ("qa_1", "qa_2")):
            prompts = {runner.build_ruler(task, 2048, 1234, 0, None)[0]
                       for task in family}
            self.assertEqual(len(prompts), len(family), family)

    def test_ruler_prompt_is_stable_across_calls(self):
        a = runner.build_ruler("vt", 2048, 7, 3, None)
        b = runner.build_ruler("vt", 2048, 7, 3, None)
        self.assertEqual(a, b)

class FamilyTable(unittest.TestCase):
    def test_table_matches_the_architectures_serve_supports(self):
        # architecture.rs names every class the MLX and torch servers load;
        # each needs a family. Families only the portable backend runs (the
        # phone-sized Qwen3.5) are outside this harness: it measures a served
        # checkpoint against mlx_lm or libtorch with release baselines.
        text = ARCHITECTURE_RS.read_text().split("#[cfg(test)]")[0]
        classes = set()
        for spec in text.split("Spec {"):
            names = re.search(r"\bnames: &\[(.*?)\]", spec, re.S)
            backends = re.search(r"\bbackends: &\[(.*?)\]", spec, re.S)
            if not names:  # the struct definition, not a table row
                continue
            self.assertTrue(backends, spec[:200])
            if re.search(r"Backend::(?:Mlx|Torch)\b", backends.group(1)):
                classes.update(re.findall(r'"(\w+)"', names.group(1)))
        known = {name for fam in families.FAMILIES.values()
                 for name in fam.architectures}
        self.assertTrue(classes, "no architecture classes found in architecture.rs")
        self.assertEqual(classes, known)

    def test_resolve_from_config(self):
        self.assertEqual(families.resolve("auto", str(QWEN4_DIR))[0].name, "qwen4")
        self.assertEqual(families.resolve(None, str(ZAYA_DIR))[0].name, "zaya")
        self.assertEqual(families.resolve("zaya", None)[0].name, "zaya")

    def test_resolve_refuses_what_it_cannot_identify(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "config.json").write_text(json.dumps(
                {"architectures": ["Qwen4MoeForCausalLM", "ZayaForCausalLM"]}))
            for requested in ("auto", "zaya"):
                with self.assertRaises(families.FamilyError):
                    families.resolve(requested, tmp)
        with self.assertRaises(families.FamilyError):
            families.resolve("auto", None)
        with self.assertRaises(families.FamilyError):
            families.resolve("qwen4", str(ZAYA_DIR))
        with self.assertRaises(families.FamilyError):
            families.resolve("llama", None)


if __name__ == "__main__":
    unittest.main()
