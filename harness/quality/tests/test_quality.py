"""Self-tests for the quality harness.

Run: python3 -m unittest discover -s harness/quality/tests -p 'test_*.py' -v
"""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN_PATH = ROOT / "run.py"
SCHEMA_PATH = ROOT / "schema.json"
DEFAULT_FIXTURE = ROOT / "fixtures" / "dryrun.json"
FAILING_FIXTURE = ROOT / "fixtures" / "failing.json"
FAKE_RUNNER = ROOT / "fixtures" / "fake_runner.py"

_spec = importlib.util.spec_from_file_location("quality_run", RUN_PATH)
assert _spec is not None and _spec.loader is not None
quality = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(quality)


# --------------------------------------------------------------------------- #
# minimal JSON Schema check (no external dependency)
# --------------------------------------------------------------------------- #


def schema_errors(instance, schema, root=None, path="$"):
    root = root if root is not None else schema
    errors = []
    if "$ref" in schema:
        ref = schema["$ref"]
        if not ref.startswith("#/$defs/"):
            return [f"{path}: unsupported $ref {ref}"]
        return schema_errors(instance, root["$defs"][ref.split("/")[-1]], root, path)
    if "const" in schema and instance != schema["const"]:
        errors.append(f"{path}: expected const {schema['const']!r}")
    if "enum" in schema and instance not in schema["enum"]:
        errors.append(f"{path}: expected one of {schema['enum']!r}")
    expected = schema.get("type")
    if expected is not None:
        kinds = expected if isinstance(expected, list) else [expected]
        def is_kind(kind):
            if kind == "null":
                return instance is None
            if kind == "boolean":
                return isinstance(instance, bool)
            if kind == "integer":
                return isinstance(instance, int) and not isinstance(instance, bool)
            if kind == "number":
                return isinstance(instance, (int, float)) and not isinstance(instance, bool)
            if kind == "string":
                return isinstance(instance, str)
            if kind == "array":
                return isinstance(instance, list)
            if kind == "object":
                return isinstance(instance, dict)
            return False
        if not any(is_kind(kind) for kind in kinds):
            errors.append(f"{path}: expected {expected}, got {type(instance).__name__}")
            return errors
    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if isinstance(instance, float) and not math.isfinite(instance):
            errors.append(f"{path}: non-finite number")
        if "minimum" in schema and instance < schema["minimum"]:
            errors.append(f"{path}: below minimum")
        if "exclusiveMinimum" in schema and instance <= schema["exclusiveMinimum"]:
            errors.append(f"{path}: not above exclusiveMinimum")
        if "maximum" in schema and instance > schema["maximum"]:
            errors.append(f"{path}: above maximum")
    if isinstance(instance, dict):
        for key in schema.get("required", []):
            if key not in instance:
                errors.append(f"{path}: missing {key!r}")
        properties = schema.get("properties", {})
        for key, value in instance.items():
            if key in properties:
                errors.extend(schema_errors(value, properties[key], root, f"{path}.{key}"))
            elif schema.get("additionalProperties") is False:
                errors.append(f"{path}: unexpected key {key!r}")
            elif isinstance(schema.get("additionalProperties"), dict):
                errors.extend(
                    schema_errors(value, schema["additionalProperties"], root, f"{path}.{key}")
                )
    if isinstance(instance, list):
        if len(instance) < schema.get("minItems", 0):
            errors.append(f"{path}: fewer than minItems")
        if "items" in schema:
            for i, value in enumerate(instance):
                errors.extend(schema_errors(value, schema["items"], root, f"{path}[{i}]"))
    return errors


def _cli(*args, env=None, timeout=120):
    child_env = os.environ.copy()
    child_env.pop("TACHYON_RUN_QWEN4", None)
    if env:
        child_env.update(env)
    return subprocess.run(
        [sys.executable, str(RUN_PATH), *args],
        capture_output=True, text=True, timeout=timeout, env=child_env,
        cwd=str(ROOT.parent.parent),
    )


class QualityDryRun(unittest.TestCase):
    def test_dry_run_exits_zero_schema_valid(self):
        proc = _cli("--dry-run")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads(proc.stdout)
        self.assertEqual(quality.validate_report(report), [])
        schema = json.loads(SCHEMA_PATH.read_text())
        self.assertEqual(schema_errors(report, schema), [])
        self.assertEqual(report["schema"], "tachyon-quality/1")
        self.assertTrue(report["simulated"])
        self.assertFalse(report["gate"])
        self.assertTrue(report["ok"])
        self.assertEqual([row["context_tokens"] for row in report["kld"]["contexts"]],
                         [16384, 32768, 65536])
        self.assertTrue(all(row["ok"] for row in report["kld"]["contexts"]))
        self.assertEqual(set(report["tasks"]), {"gsm8k", "ceval"})

    def test_out_and_validate_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "report.json"
            proc = _cli("--dry-run", "--out", str(out))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(out.exists())
            check = _cli("--validate", str(out))
            self.assertEqual(check.returncode, 0, check.stderr)
            payload = json.loads(check.stdout)
            self.assertTrue(payload["ok"])
            self.assertTrue(payload["assertions_ok"])

    def test_runner_protocol_with_fake_child(self):
        proc = _cli("--runner-cmd", f"{sys.executable} {FAKE_RUNNER}")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads(proc.stdout)
        self.assertEqual(quality.validate_report(report), [])
        self.assertEqual(schema_errors(report, json.loads(SCHEMA_PATH.read_text())), [])
        self.assertEqual(report["mode"], "runner")
        self.assertFalse(report["simulated"])
        self.assertTrue(report["ok"])
        self.assertEqual(report["env"]["model"], "/tmp/fake")

    def test_print_schema_matches_file(self):
        proc = _cli("--print-schema")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(json.loads(proc.stdout), json.loads(SCHEMA_PATH.read_text()))

    def test_validate_rejects_corruption(self):
        report = json.loads(_cli("--dry-run").stdout)
        cases = []
        missing = copy.deepcopy(report)
        missing.pop("kld")
        cases.append(missing)
        bad_ok = copy.deepcopy(report)
        bad_ok["ok"] = False
        cases.append(bad_ok)
        nan_mean = copy.deepcopy(report)
        nan_mean["kld"]["contexts"][0]["mean"] = math.nan
        cases.append(nan_mean)
        inconsistent = copy.deepcopy(report)
        inconsistent["kld"]["contexts"][0]["threshold"] = 0.0001
        cases.append(inconsistent)
        schema = json.loads(SCHEMA_PATH.read_text())
        for case in cases:
            self.assertTrue(quality.validate_report(case))
        # Structural schema violations are a separate layer.
        for case in (missing, nan_mean):
            self.assertTrue(schema_errors(case, schema))


class QualityScoring(unittest.TestCase):
    def test_failure_fixture_scores(self):
        proc = _cli("--dry-run", "--fixture", str(FAILING_FIXTURE))
        self.assertEqual(proc.returncode, 1, proc.stderr)
        report = json.loads(proc.stdout)
        self.assertEqual(quality.validate_report(report), [])
        self.assertFalse(report["ok"])
        self.assertFalse(report["kld"]["ok"])
        self.assertFalse(report["ruler"]["ok"])
        by_name = {item["name"]: item for item in report["assertions"]}
        self.assertFalse(by_name["kld_gate"]["ok"])
        self.assertFalse(by_name["ruler_no_regression"]["ok"])
        self.assertFalse(by_name["task_no_regression"]["ok"])
        self.assertFalse(report["tasks"]["gsm8k"]["ok"])
        self.assertGreater(report["tasks"]["gsm8k"]["drop_points"], 2.0)

    def test_threshold_boundary(self):
        at = quality.score_kld(65536, [0.02, 0.02], 0.02)
        self.assertTrue(at["ok"])
        above = quality.score_kld(65536, [0.020001], 0.02)
        self.assertFalse(above["ok"])
        small = quality.score_kld(16384, [0.005], 0.02)
        self.assertAlmostEqual(small["threshold"], 0.005)
        self.assertTrue(small["ok"])
        self.assertFalse(quality.score_kld(16384, [0.0051], 0.02)["ok"])

    def test_q4_audit_threshold(self):
        proc = _cli("--dry-run", "--kv-quant", "q4")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads(proc.stdout)
        self.assertEqual(report["config"]["kld_threshold_64k"], 0.04)
        self.assertTrue(report["kld"]["ok"])
        # The same numbers fail the q8 gate but pass the q4 audit.
        proc = _cli("--dry-run", "--kv-quant", "q4",
                    "--fixture", str(FAILING_FIXTURE))
        self.assertEqual(proc.returncode, 1)
        report = json.loads(proc.stdout)
        self.assertTrue(report["kld"]["ok"])
        self.assertFalse(report["ok"])

    def test_baseline_override_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            baseline = Path(tmp) / "baseline.json"
            baseline.write_text(json.dumps({
                "ruler": {
                    "16384": {"niah_single_1": 1.0, "niah_multikey_1": 1.0,
                              "niah_multivalue": 1.0, "vt": 1.0, "qa_1": 1.0},
                    "32768": {"niah_single_1": 1.0, "niah_multikey_1": 1.0,
                              "niah_multivalue": 1.0, "vt": 1.0, "qa_1": 1.0},
                    "65536": {"niah_single_1": 1.0, "niah_multikey_1": 1.0,
                              "niah_multivalue": 1.0, "vt": 1.0, "qa_1": 1.0},
                },
                "tasks": {"gsm8k": {"score": 1.0}, "ceval": {"score": 1.0}},
            }))
            proc = _cli("--dry-run", "--baseline", str(baseline))
            self.assertEqual(proc.returncode, 1)
            report = json.loads(proc.stdout)
            self.assertFalse(report["ruler"]["ok"])
            self.assertFalse(report["tasks"]["gsm8k"]["ok"])

    def test_token_hash_instability_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = json.loads(DEFAULT_FIXTURE.read_text())
            fixture["token_hashes"] = [1, 2]
            path = Path(tmp) / "unstable.json"
            path.write_text(json.dumps(fixture))
            proc = _cli("--dry-run", "--fixture", str(path))
            self.assertEqual(proc.returncode, 1, proc.stderr)
            report = json.loads(proc.stdout)
            by_name = {item["name"]: item for item in report["assertions"]}
            self.assertFalse(by_name["token_hash_stable"]["ok"])
            self.assertFalse(report["ok"])


class QualitySafety(unittest.TestCase):
    def test_env_guard(self):
        proc = _cli("--dry-run", env={"TACHYON_RUN_QWEN4": "1"})
        self.assertEqual(proc.returncode, 2)
        self.assertIn("refusing", proc.stderr)

    def test_qwen4_runner_refused(self):
        proc = _cli("--runner-cmd", "echo qwen4")
        self.assertEqual(proc.returncode, 2)
        self.assertIn("refusing", proc.stderr)

    def test_missing_context_fixture(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = json.loads(DEFAULT_FIXTURE.read_text())
            fixture["kld"].pop("65536")
            path = Path(tmp) / "short.json"
            path.write_text(json.dumps(fixture))
            proc = _cli("--dry-run", "--fixture", str(path))
            self.assertEqual(proc.returncode, 2)
            self.assertIn("65536", proc.stderr)

    def test_no_mode_is_an_error(self):
        proc = _cli()
        self.assertEqual(proc.returncode, 2)
        self.assertIn("--dry-run", proc.stderr)


if __name__ == "__main__":
    unittest.main()
