"""Self-tests for the soak harness.

Run: python3 -m unittest discover -s harness/soak/tests -p 'test_*.py' -v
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

_spec = importlib.util.spec_from_file_location("soak_run", RUN_PATH)
assert _spec is not None and _spec.loader is not None
soak = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(soak)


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


def _fixture_with(tmp: Path | str, **changes) -> Path:
    tmp = Path(tmp)
    fixture = json.loads(DEFAULT_FIXTURE.read_text())
    for key, value in changes.items():
        if key == "template":
            fixture["template"].update(value)
        else:
            fixture[key] = value
    path = tmp / "fixture.json"
    path.write_text(json.dumps(fixture))
    return path


class SoakDryRun(unittest.TestCase):
    def test_dry_run_exits_zero_schema_valid(self):
        proc = _cli("--dry-run")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads(proc.stdout)
        self.assertEqual(soak.validate_report(report), [])
        self.assertEqual(schema_errors(report, json.loads(SCHEMA_PATH.read_text())), [])
        self.assertEqual(report["schema"], "tachyon-soak/1")
        self.assertTrue(report["simulated"])
        self.assertFalse(report["gate"])
        self.assertTrue(report["ok"])
        self.assertEqual(len(report["samples"]), 60)
        self.assertEqual(len(report["thermal"]["samples"]), 600)
        self.assertEqual(report["metrics"]["wall_s"], 600.0)
        self.assertEqual(report["metrics"]["itl_p99_decay_ratio"], 1.0)
        self.assertEqual(report["metrics"]["wired_growth_pct"], 0.0)
        self.assertTrue(report["thermal"]["valid"])
        self.assertTrue(report["energy"]["sampled"])
        self.assertAlmostEqual(report["energy"]["j_per_token"], 0.0609375)
        self.assertFalse(report["energy"]["comparable_to_b1"])
        self.assertTrue(report["metrics"]["token_hash_stable"])

    def test_out_and_validate_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "soak.json"
            proc = _cli("--dry-run", "--out", str(out))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            check = _cli("--validate", str(out))
            self.assertEqual(check.returncode, 0, check.stderr)
            payload = json.loads(check.stdout)
            self.assertTrue(payload["ok"])
            self.assertTrue(payload["assertions_ok"])

    def test_runner_protocol_with_fake_child(self):
        proc = _cli("--runner-cmd", f"{sys.executable} {FAKE_RUNNER}")
        # The host may swap under an unrelated model process; zero_swap is
        # environmental, so accept exit 1 but never a protocol/schema failure.
        self.assertIn(proc.returncode, (0, 1), proc.stderr)
        report = json.loads(proc.stdout)
        self.assertEqual(soak.validate_report(report), [])
        self.assertEqual(schema_errors(report, json.loads(SCHEMA_PATH.read_text())), [])
        self.assertEqual(report["mode"], "runner")
        self.assertFalse(report["simulated"])
        self.assertEqual(len(report["samples"]), 60)
        self.assertTrue(report["metrics"]["token_hash_stable"])
        by_name = {item["name"]: item for item in report["assertions"]}
        for name in ("wired_growth_le_2pct", "thermal_valid", "itl_p99_no_decay",
                     "token_hash_stable", "wall_energy_measured",
                     "bucket_completeness", "finite_metrics"):
            self.assertTrue(by_name[name]["ok"], (name, by_name[name]["detail"]))
        self.assertEqual(report["ok"], all(item["ok"] for item in report["assertions"]))
        if proc.returncode == 1:
            self.assertFalse(by_name["zero_swap"]["ok"])

    def test_print_schema_matches_file(self):
        proc = _cli("--print-schema")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(json.loads(proc.stdout), json.loads(SCHEMA_PATH.read_text()))

    def test_validate_rejects_corruption(self):
        report = json.loads(_cli("--dry-run").stdout)
        cases = []
        missing = copy.deepcopy(report)
        missing.pop("energy")
        cases.append(missing)
        bad_ok = copy.deepcopy(report)
        bad_ok["ok"] = False
        cases.append(bad_ok)
        nan = copy.deepcopy(report)
        nan["samples"][0]["decode_tps"] = math.nan
        cases.append(nan)
        bad_thermal = copy.deepcopy(report)
        bad_thermal["thermal"]["valid"] = False
        cases.append(bad_thermal)
        unsorted = copy.deepcopy(report)
        unsorted["samples"][0]["itl_ms_p99"] = 0.1
        cases.append(unsorted)
        schema = json.loads(SCHEMA_PATH.read_text())
        for case in cases:
            self.assertTrue(soak.validate_report(case))
        # Structural schema violations are a separate layer.
        for case in (missing, nan):
            self.assertTrue(schema_errors(case, schema))

    def test_short_duration_has_correct_bucket_count(self):
        proc = _cli("--dry-run", "--duration-s", "60", "--bucket-s", "10")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads(proc.stdout)
        self.assertEqual(len(report["samples"]), 6)
        self.assertGreater(report["metrics"]["itl_p99_decay_ratio"], 0)


class SoakScoring(unittest.TestCase):
    def test_failure_fixture_scores(self):
        proc = _cli("--dry-run", "--fixture", str(FAILING_FIXTURE))
        self.assertEqual(proc.returncode, 1, proc.stderr)
        report = json.loads(proc.stdout)
        self.assertEqual(soak.validate_report(report), [])
        self.assertFalse(report["ok"])
        self.assertFalse(report["thermal"]["valid"])
        self.assertGreater(len(report["thermal"]["invalid_events"]), 0)
        self.assertGreater(report["metrics"]["wired_growth_pct"], 2.0)
        self.assertGreater(report["metrics"]["itl_p99_decay_ratio"], 1.2)
        self.assertGreater(report["swap"]["swapouts_delta"], 0)
        self.assertTrue(report["metrics"]["token_hash_stable"])
        by_name = {item["name"]: item for item in report["assertions"]}
        for name in ("zero_swap", "wired_growth_le_2pct", "thermal_valid",
                     "itl_p99_no_decay"):
            self.assertFalse(by_name[name]["ok"], name)

    def test_thermal_only_invalidation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _fixture_with(
                tmp,
                events=[{"t_s": 300.0, "thermal_level": 2,
                         "pressure": "serious"}],
            )
            proc = _cli("--dry-run", "--fixture", str(path))
            self.assertEqual(proc.returncode, 1, proc.stderr)
            report = json.loads(proc.stdout)
            self.assertFalse(report["thermal"]["valid"])
            by_name = {item["name"]: item for item in report["assertions"]}
            self.assertFalse(by_name["thermal_valid"]["ok"])
            for name in ("zero_swap", "wired_growth_le_2pct", "itl_p99_no_decay",
                         "token_hash_stable", "wall_energy_measured"):
                self.assertTrue(by_name[name]["ok"], name)

    def test_thermal_boundary(self):
        ok = {"cpu_speed_limit": 100, "thermal_level": 1,
              "pressure": "nominal"}
        self.assertIsNone(soak.thermal_invalid(ok, 100, 2))
        for sample in (
            {"cpu_speed_limit": 99, "thermal_level": 0, "pressure": "nominal"},
            {"cpu_speed_limit": 100, "thermal_level": 2, "pressure": "fair"},
            {"cpu_speed_limit": 100, "thermal_level": 0, "pressure": "serious"},
            {"cpu_speed_limit": None, "thermal_level": None, "pressure": "critical"},
        ):
            self.assertIsNotNone(soak.thermal_invalid(sample, 100, 2), sample)
        self.assertIsNone(soak.thermal_invalid(
            {"cpu_speed_limit": None, "thermal_level": None, "pressure": None}, 100, 2))

    def test_energy_missing_fails_unless_waived(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = json.loads(DEFAULT_FIXTURE.read_text())
            fixture["template"].pop("wall_watts")
            path = Path(tmp) / "no-energy.json"
            path.write_text(json.dumps(fixture))
            proc = _cli("--dry-run", "--fixture", str(path))
            self.assertEqual(proc.returncode, 1)
            report = json.loads(proc.stdout)
            by_name = {item["name"]: item for item in report["assertions"]}
            self.assertFalse(by_name["wall_energy_measured"]["ok"])
            self.assertFalse(report["energy"]["sampled"])
            self.assertIsNone(report["energy"]["j_per_token"])
            proc = _cli("--dry-run", "--fixture", str(path), "--no-require-energy")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            report = json.loads(proc.stdout)
            self.assertIsNone(report["energy"]["j_per_token"])
            self.assertTrue(report["ok"])

    def test_token_hash_instability(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _fixture_with(tmp, token_hash_change_bucket=30)
            proc = _cli("--dry-run", "--fixture", str(path))
            self.assertEqual(proc.returncode, 1)
            report = json.loads(proc.stdout)
            self.assertFalse(report["metrics"]["token_hash_stable"])
            self.assertEqual(len(set(report["metrics"]["token_hashes"])), 2)

    def test_wired_growth_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            pass_path = _fixture_with(
                tmp, drift={"wired_pct_per_bucket": 0.0003})
            proc = _cli("--dry-run", "--fixture", str(pass_path))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertLessEqual(json.loads(proc.stdout)["metrics"]["wired_growth_pct"], 2.0)
            fail_path = _fixture_with(
                tmp, drift={"wired_pct_per_bucket": 0.0004})
            proc = _cli("--dry-run", "--fixture", str(fail_path))
            self.assertEqual(proc.returncode, 1)
            report = json.loads(proc.stdout)
            by_name = {item["name"]: item for item in report["assertions"]}
            self.assertFalse(by_name["wired_growth_le_2pct"]["ok"])

    def test_p99_decay_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            pass_path = _fixture_with(
                tmp, drift={"itl_p99_pct_per_bucket": 0.002})
            proc = _cli("--dry-run", "--fixture", str(pass_path))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            fail_path = _fixture_with(
                tmp, drift={"itl_p99_pct_per_bucket": 0.006})
            proc = _cli("--dry-run", "--fixture", str(fail_path))
            self.assertEqual(proc.returncode, 1)
            by_name = {item["name"]: item
                       for item in json.loads(proc.stdout)["assertions"]}
            self.assertFalse(by_name["itl_p99_no_decay"]["ok"])

    def test_dependent_chain_energy_is_b1(self):
        proc = _cli("--dry-run", "--workload", "dependent_chain",
                    "--concurrency", "1")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads(proc.stdout)
        self.assertTrue(report["energy"]["comparable_to_b1"])
        self.assertEqual(report["config"]["workload"], "dependent_chain")
        proc = _cli("--dry-run", "--workload", "dependent_chain")
        self.assertEqual(proc.returncode, 2)


class SoakSafety(unittest.TestCase):
    def test_env_guard(self):
        proc = _cli("--dry-run", env={"TACHYON_RUN_QWEN4": "1"})
        self.assertEqual(proc.returncode, 2)
        self.assertIn("refusing", proc.stderr)

    def test_qwen4_runner_refused(self):
        proc = _cli("--runner-cmd", "echo qwen4")
        self.assertEqual(proc.returncode, 2)
        self.assertIn("refusing", proc.stderr)

    def test_no_mode_is_an_error(self):
        proc = _cli()
        self.assertEqual(proc.returncode, 2)
        self.assertIn("--dry-run", proc.stderr)


if __name__ == "__main__":
    unittest.main()
