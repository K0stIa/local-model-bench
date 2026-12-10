import ast
import importlib.util
from hashlib import sha256
from io import StringIO
from itertools import product
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from bench.core import select_tasks
from bench.metrics import task_account, turn_account
from bench.status import result_status
from bench.suites import load_suite
from scripts import audit_independent as auditor


REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "audit_independent.py"
FIXTURE = REPO / "tests" / "fixtures" / "independent_audit"
ALPHA_HUMANEVAL = "synthetic-alpha/full-humanevalplus.jsonl"
ALPHA_RESUME = "synthetic-alpha/full-humanevalplus-resume.jsonl"
BETA_HUMANEVAL = "synthetic-beta/full-humanevalplus.jsonl"
STATUS_TRACE = "status.jsonl"

spec = importlib.util.spec_from_file_location("expanded_summary", SCRIPT.with_name("summarize_expanded.py"))
exporter = importlib.util.module_from_spec(spec)
with patch.object(sys, "path", sys.path.copy()):
    spec.loader.exec_module(exporter)


class AuditParityTests(unittest.TestCase):
    def test_expanded_fixture_matches_real_exporter(self):
        raw = FIXTURE / "raw"
        suites = {}
        models = sorted(path.name for path in raw.iterdir())
        for suite in ("humanevalplus", "bfcl", "assist-mini"):
            tasks = []
            for path in sorted((raw / models[0]).glob(f"full-{suite}*.jsonl")):
                rows = (json.loads(line) for line in path.read_text().splitlines())
                for row in rows:
                    if row["type"] != "result":
                        continue
                    key, request = row["task"], row["request"]
                    system, *messages = request["messages"]
                    task = {"id": key, "system": system["content"], "messages": messages}
                    if suite == "bfcl":
                        task.update(category=key.removeprefix("bfcl_").rsplit("_", 1)[0], tools=request["tools"])
                    elif suite == "assist-mini":
                        task["category"] = key.split("/")[1]
                    else:
                        task["source"] = {"base_input": [[1]], "plus_input": []}
                    tasks.append(task)
            suites[suite] = tasks
        with (patch.object(exporter, "MODELS", models),
              patch.object(exporter, "SUITES", {suite: len(tasks) for suite, tasks in suites.items()}),
              patch.object(exporter, "load_suite", side_effect=suites.__getitem__)):
            report = exporter.audit(raw)
        # The exporter hardcodes the full publication's attempt count.
        report["full_attempts"] = sum(map(len, suites.values())) * len(models)
        self.assertEqual(json.loads((FIXTURE / "SUMMARY.json").read_text()), report)

    def test_public_expected_task_ids_match_seed_42_selection(self):
        path = REPO / "results" / "public-20261107" / "EXPECTED_TASKS.json"
        expected = json.loads(path.read_text())
        selected = {
            suite: [task["id"] for task in select_tasks(load_suite(suite), count, 42)]
            for suite, count in (("humanevalplus", 164), ("bfcl", 100), ("assist-mini", 32))
        }
        self.assertEqual({suite: len(ids) for suite, ids in expected.items()},
                         {"humanevalplus": 164, "bfcl": 100, "assist-mini": 32})
        self.assertEqual(expected, selected)

    def test_legacy_status_matches_bench(self):
        errors = ["MemoryError", "numpy._core._exceptions._ArrayMemoryError",
                  "SyntaxError", "AssertionError", "ValueError"]
        frame = '  File "candidate.py", line 1\n    candidate()\n'
        stderrs = [None, "", "unrelated output",
                   *(f"{error}: example" for error in errors),
                   *(f"Traceback (most recent call last):\n{frame}{error}: example" for error in errors),
                   f"{frame}MemoryError: example"]
        for code, stderr, limit, input_cases, wall, timeout, mode in product(
                (-9, 137, -24, 152, 0, 1, None), stderrs, (None, 30), (False, True),
                (None, 29, 59, 60), (False, True), ("normal", "length", "truncated", "error", "pass")):
            execution = {"returncode": code, "timeout": timeout, "wall_s": wall}
            if stderr is not None:
                execution["stderr"] = stderr
            if limit is not None:
                execution["cpu_limit_s"] = limit
            score = {"functional_pass": mode == "pass", "execution": execution}
            if input_cases:
                score["input_cases"] = 2
            if mode == "truncated":
                score["truncated"] = True
            row = {"score": score, "finish_reason": "length" if mode in ("length", "error") else "stop"}
            if mode == "error":
                row["error"] = "synthetic error"
            self.assertEqual(auditor.legacy_status(row, score, "fixture"), result_status(row), row)


class IndependentAuditTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.raw = shutil.copytree(FIXTURE / "raw", self.root / "raw")
        self.summary = self.root / "SUMMARY.json"
        shutil.copyfile(FIXTURE / "SUMMARY.json", self.summary)
        self.audit_md = self.root / "AUDIT.md"
        self.signoff = self.root / "AUDIT-SIGNOFF.json"

    def run_audit(self, *args):
        return subprocess.run(
            [sys.executable, "-B", str(SCRIPT), "--input-root", str(self.raw),
             "--summary", str(self.summary), *args],
            capture_output=True, text=True, check=False,
        )

    def assert_audit_failed(self, expected, *args):
        result = self.run_audit(*args)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn(expected, result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        return result.stderr

    def read_trace(self, name):
        return [json.loads(line) for line in (self.raw / name).read_text().splitlines()]

    def write_trace(self, name, rows):
        (self.raw / name).write_text("".join(json.dumps(row) + "\n" for row in rows))

    def write_summary(self, summary):
        self.summary.write_text(json.dumps(summary))

    def write_two_seed_trace(self, *seed_pairs):
        manifest, row, *_ = self.read_trace(ALPHA_HUMANEVAL)
        manifest.update(task_ids=[row["task"]], sampling_seeds=[7, 8])
        rows = [
            dict(row, sampling_seed=planned, request=dict(row["request"], seed=recorded))
            for planned, recorded in seed_pairs
        ]
        self.write_trace(ALPHA_HUMANEVAL, [manifest, *rows])
        self.summary.write_text(self.bench_report(ALPHA_HUMANEVAL))
        return row["task"]

    def bench_report(self, name, *args):
        return subprocess.run(
            [sys.executable, "-B", "-m", "bench", "report", str(self.raw / name), *args],
            cwd=REPO, capture_output=True, text=True, check=True,
        ).stdout

    def status_report(self):
        shutil.copyfile(FIXTURE / STATUS_TRACE, self.raw / STATUS_TRACE)
        return json.loads(self.bench_report(STATUS_TRACE))

    def summary_metrics(self, stdout, group):
        prefix = group + " "
        line = next(line for line in stdout.splitlines() if line.startswith(prefix))
        return json.loads(line[len(prefix):])

    def sampled_identities(self, report):
        return [line for line in report.splitlines() if line.startswith("Identity ")]

    def test_ast_allows_only_absolute_stdlib_imports(self):
        tree = ast.parse(SCRIPT.read_text(), filename=str(SCRIPT))
        sys_attributes = {
            node.value for node in ast.walk(tree)
            if isinstance(node, ast.Attribute) and node.attr in {"exit", "stderr"}
        }
        sys_names = {"sys"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                sys_names.update(alias.asname or alias.name for alias in node.names if alias.name == "sys")
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                self.assertEqual(node.level, 0)
                modules = [node.module]
                if node.module == "sys":
                    self.assertTrue(all(alias.name in {"exit", "stderr"} for alias in node.names))
            else:
                self.assertFalse(isinstance(node, ast.Name) and node.id == "__import__")
                self.assertFalse(isinstance(node, ast.Attribute) and node.attr == "__import__")
                self.assertFalse(isinstance(node, ast.Constant) and node.value == "__import__")
                if isinstance(node, ast.Name) and node.id in sys_names:
                    self.assertIn(node, sys_attributes, "only sys.exit and sys.stderr may be accessed")
                continue
            self.assertTrue(all(alias.name != "__import__" for alias in node.names))
            for module in modules:
                package = module.split(".")[0]
                self.assertNotIn(package, {"bench", "importlib", "runpy"})
                self.assertIn(package, sys.stdlib_module_names)

    def test_reproduces_summary_for_two_models_and_three_suites_with_resume(self):
        result = self.run_audit()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("24 attempts", result.stdout)
        self.assertIn("6 model/suite groups", result.stdout)
        metrics = self.summary_metrics(result.stdout, "synthetic-beta/humanevalplus")
        self.assertEqual(metrics["errors"], 0)
        self.assertFalse(self.audit_md.exists())
        self.assertFalse(self.signoff.exists())

    def publish_task_times(self, total=1.2):
        summary = json.loads(self.summary.read_text())
        suite = summary["models"]["synthetic-alpha"]["suites"]["humanevalplus"]
        for name in (ALPHA_HUMANEVAL, ALPHA_RESUME):
            path = self.raw / name
            original_hash = sha256(path.read_bytes()).hexdigest()
            rows = self.read_trace(name)
            for row in rows:
                if row["type"] == "result":
                    account = task_account([turn_account(row["response"], row["wall_s"])])
                    row.update(tokens=account["tokens"], time=account["time"])
                    row["time"].update(grading_s=0.2, total_task_s=99)
            self.write_trace(name, rows)
            for entry in suite["provenance"]:
                if entry["result_file_sha256"] == original_hash:
                    entry["result_file_sha256"] = sha256(path.read_bytes()).hexdigest()
        suite["time"].update(
            total_task_s_total=total, median_total_task_s=0.4, attempts_with_total_task=3,
        )
        self.write_summary(summary)

    def test_published_task_times_pass_with_independently_recomputed_totals(self):
        self.publish_task_times()
        result = self.run_audit()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Audit passed for 24 attempts", result.stdout)

    def test_wrong_published_task_time_total_fails(self):
        self.publish_task_times(total=9)
        stderr = self.assert_audit_failed("time.total_task_s_total")
        self.assertNotIn("unverified numeric field", stderr)

    def test_flat_token_and_time_sums(self):
        result = self.run_audit()
        self.assertEqual(result.returncode, 0, result.stderr)
        alpha = self.summary_metrics(result.stdout, "synthetic-alpha/humanevalplus")
        self.assertEqual(
            {key: alpha[key] for key in ("prompt_tokens", "completion_tokens", "total_tokens",
                                         "wall_seconds", "prompt_ms", "predicted_ms")},
            {"prompt_tokens": 36, "completion_tokens": 6, "total_tokens": 42,
             "wall_seconds": 0.6, "prompt_ms": 30, "predicted_ms": 150},
        )
        beta = self.summary_metrics(result.stdout, "synthetic-beta/assist-mini")
        self.assertEqual(beta["wall_seconds"], 0.6)
        self.assertIsNone(beta["prompt_tokens"])
        self.assertIsNone(beta["predicted_ms"])

    def test_bench_report_preserves_existing_json_and_audits_both_wilson_denominators(self):
        shutil.copyfile(FIXTURE / STATUS_TRACE, self.raw / STATUS_TRACE)
        output = self.bench_report(STATUS_TRACE)
        report = json.loads(output)
        self.assertEqual((report["truncated"], report["length_finishes"]), (1, 2))
        self.assertEqual(report["pass_at_1_without_exclusions"], 0.25)
        self.assertEqual(report["pass_at_1_with_exclusions"], 0.5)
        self.assertEqual(report["pass_at_1_denominator_with_exclusions"], 2)
        self.assertEqual(report["tokens"]["completion_tokens_total"], 18)
        self.assertEqual(report["time"]["total_wall_s"], 1.0255)
        for mode, expected in (
            ("without_exclusions", (0.045587260809701, 0.699358157417598)),
            ("with_exclusions", (0.094531205734231, 0.905468794265769)),
        ):
            low, high = report[f"pass_at_1_{mode}_wilson_95"]
            self.assertAlmostEqual(low, expected[0], delta=1e-12)
            self.assertAlmostEqual(high, expected[1], delta=1e-12)
        self.summary.write_text(output)
        result = self.run_audit("--trace-glob", STATUS_TRACE)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("4 attempts", result.stdout)
        self.assert_audit_failed("requires exactly one model/suite group")

        report["pass_at_1_with_exclusions_wilson_95"][1] += 1e-6
        self.write_summary(report)
        self.assert_audit_failed(".pass_at_1_with_exclusions_wilson_95[1]",
                                 "--trace-glob", STATUS_TRACE)

    def test_audits_real_uneven_seed_summary_and_rejects_tampering(self):
        shutil.copyfile(FIXTURE / STATUS_TRACE, self.raw / STATUS_TRACE)
        manifest, *rows = self.read_trace(STATUS_TRACE)
        manifest.update(sampling_seeds=[7, 8])
        records = []
        for seed in (7, 8):
            for index, row in enumerate(rows):
                record = dict(row, sampling_seed=seed, request=dict(row['request'], seed=seed))
                if (seed, index) in {(7, 3), (8, 0)}:
                    record.update(error='Synthetic transport failure', score={
                        'functional_pass': False, 'strict_pass': False, 'status': 'infra_error',
                    })
                records.append(record)
        self.write_trace(STATUS_TRACE, [manifest, *records])
        output = self.bench_report(STATUS_TRACE)
        self.summary.write_text(output)
        result = self.run_audit('--trace-glob', STATUS_TRACE)
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = json.loads(output)['seed_summary']
        self.assertEqual(summary['bootstrap_ci'], [0., 1.])
        for field, value, path in (
            ('mean', .4, '.mean'),
            ('bootstrap_ci', [.1, 1.], '.bootstrap_ci[0]'),
            ('bootstrap_draws_used', 1999, '.bootstrap_draws_used'),
            ('per_seed', [dict(summary['per_seed'][0], pass_at_1=.25), summary['per_seed'][1]],
             '.per_seed[0].pass_at_1'),
        ):
            with self.subTest(field=field):
                report = json.loads(output)
                report['seed_summary'][field] = value
                self.write_summary(report)
                self.assert_audit_failed(f'.seed_summary{path}', '--trace-glob', STATUS_TRACE)

    def test_bench_report_markdown_has_both_pass_at_1_intervals(self):
        shutil.copyfile(FIXTURE / STATUS_TRACE, self.raw / STATUS_TRACE)
        table = self.bench_report(STATUS_TRACE, "--format", "markdown")
        self.assertIn("Wilson score interval for a proportion over tasks", table)
        self.assertIn("| pass@1 without exclusions | 0.2500 [0.0456; 0.6994] |", table)
        self.assertIn("| pass@1 with exclusions | 0.5000 [0.0945; 0.9055] |", table)

    def test_empty_bench_report_has_null_bounds_and_markdown_na(self):
        path = self.raw / "empty.jsonl"
        path.write_text("")
        report = json.loads(self.bench_report(path.name))
        self.assertEqual(report["attempted"], 0)
        for mode in ("with_exclusions", "without_exclusions"):
            self.assertIsNone(report[f"pass_at_1_{mode}"])
            self.assertIsNone(report[f"pass_at_1_{mode}_wilson_95"])
        table = self.bench_report(path.name, "--format", "markdown")
        self.assertIn("| pass@1 without exclusions | n/a |", table)
        self.assertIn("| pass@1 with exclusions | n/a |", table)

    def test_accepts_current_and_legacy_reports_for_legacy_trace(self):
        report = json.loads(self.bench_report(BETA_HUMANEVAL))
        self.write_summary(report)
        result = self.run_audit("--trace-glob", BETA_HUMANEVAL)
        self.assertEqual(result.returncode, 0, result.stderr)

        shutil.copyfile(FIXTURE / STATUS_TRACE, self.raw / STATUS_TRACE)
        shutil.copyfile(FIXTURE / "LEGACY-SUMMARY.json", self.summary)
        result = self.run_audit("--trace-glob", STATUS_TRACE)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_mutating_status_counts_rates_or_nested_totals_fails(self):
        report = self.status_report()
        for field in (
            "timeout_cpu", "truncated", "length_finishes", "pass_at_1_without_exclusions",
            "pass_at_1_with_exclusions", "pass_at_1_denominator_with_exclusions",
            "tokens.prompt_tokens_total", "tokens.completion_tokens_total", "tokens.total_tokens",
            "time.total_wall_s", "time.total_prefill_s", "time.total_decode_s",
        ):
            with self.subTest(field=field):
                mutated = dict(report)
                group, _, key = field.rpartition(".")
                if group:
                    mutated[group] = dict(report[group], **{key: report[group][key] + 1})
                else:
                    mutated[key] += 1
                self.write_summary(mutated)
                self.assert_audit_failed(f"synthetic/assist-mini.{field}", "--trace-glob", STATUS_TRACE)

    def test_missing_measurement_does_not_verify_flat_partial_sums(self):
        self.status_report()
        rows = self.read_trace(STATUS_TRACE)
        del rows[-1]["response"]["usage"]
        del rows[-1]["response"]["timings"]
        self.write_trace(STATUS_TRACE, rows)
        report = json.loads(self.bench_report(STATUS_TRACE))
        self.write_summary(report)
        result = self.run_audit("--trace-glob", STATUS_TRACE)
        self.assertEqual(result.returncode, 0, result.stderr)
        metrics = self.summary_metrics(result.stdout, "synthetic/assist-mini")
        flat = {"prompt_tokens": 53, "completion_tokens": 14, "total_tokens": 67,
                "prompt_ms": 31.2478, "predicted_ms": 130.2478}
        for key in flat:
            self.assertIsNone(metrics[key])
        report.update(flat)
        self.write_summary(report)
        error = self.assert_audit_failed(".prompt_tokens", "--trace-glob", STATUS_TRACE)
        for key in flat:
            self.assertIn(f".{key}:", error)

    def test_unknown_fields_report_paths_and_numeric_values_fail(self):
        report = self.status_report()
        report["annotation"] = {"text": "synthetic", "flags": [True, None]}
        report["time"]["description"] = "synthetic"
        self.write_summary(report)
        result = self.run_audit("--trace-glob", STATUS_TRACE)
        self.assertEqual(result.returncode, 0, result.stderr)
        for field in (".annotation.text", ".annotation.flags[0]", ".annotation.flags[1]", ".time.description"):
            self.assertIn(f"Warning: synthetic/assist-mini{field}: unverified field", result.stderr)
        report["annotation"]["estimates"] = [0, 0.125]
        self.write_summary(report)
        error = self.assert_audit_failed(".annotation.estimates[0]", "--trace-glob", STATUS_TRACE)
        self.assertIn(".annotation.estimates[1]", error)
        self.assertIn(".time.description", error)

    def test_unverified_fields_in_expanded_summary_are_all_reported(self):
        summary = json.loads(self.summary.read_text())
        model = summary["models"]["synthetic-beta"]
        bfcl = model["suites"]["bfcl"]
        plus = model["suites"]["humanevalplus"]
        summary["annotation"] = None
        model["annotation"] = []
        bfcl["annotation"] = {}
        bfcl["categories"]["multiple"]["annotation"] = "synthetic"
        plus["resource_limit_exits"][0]["annotation"] = True
        plus["provenance"][0]["annotation"] = "synthetic"
        plus["provenance"][0]["runtime"]["sandbox"]["annotation"] = "synthetic"
        self.write_summary(summary)
        result = self.run_audit()
        self.assertEqual(result.returncode, 0, result.stderr)
        for path in (
            "annotation", "models.synthetic-beta.annotation", "models.synthetic-beta.suites.bfcl.annotation",
            "models.synthetic-beta.suites.bfcl.categories.multiple.annotation",
            "models.synthetic-beta.suites.humanevalplus.resource_limit_exits[0].annotation",
            "models.synthetic-beta.suites.humanevalplus.provenance[0].annotation",
            "models.synthetic-beta.suites.humanevalplus.provenance[0].runtime.sandbox.annotation",
        ):
            self.assertIn(f"Warning: {path}: unverified field", result.stderr)

        plus["provenance"][0]["annotation"] = 0
        self.write_summary(summary)
        self.assert_audit_failed(".provenance[0].annotation: unverified numeric field")

    def test_rounded_times_must_equal_the_exporter_rounding_exactly(self):
        report = self.status_report()
        glob = ("--trace-glob", STATUS_TRACE)
        # The recomputed total is 1.025523 s; bench.metrics rounds wall time to 4 places.
        self.assertEqual(report["time"]["total_wall_s"], 1.0255)
        for published in ("1.0255", "1.02550"):
            with self.subTest(published=published):
                self.summary.write_text(json.dumps(report).replace("1.0255", published, 1))
                result = self.run_audit(*glob)
                self.assertEqual(result.returncode, 0, result.stderr)
        for published in ("1.026", "1.03", "1", "1.0256", "1.0254"):
            with self.subTest(published=published):
                self.summary.write_text(json.dumps(report).replace("1.0255", published, 1))
                self.assert_audit_failed(".time.total_wall_s", *glob)

    def test_coverage_without_independent_lists_warns_and_expected_models_are_checked(self):
        result = self.run_audit()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("checked only against the traces' own manifests", result.stderr)
        self.assertIn("Pass --expected-models", result.stderr)
        counts = ("--expected-counts", "humanevalplus=3,bfcl=6,assist-mini=3")
        models = ("--expected-models", "synthetic-alpha,synthetic-beta")
        result = self.run_audit(*counts, *models)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("Warning", result.stderr)
        error = self.assert_audit_failed("missing expected model synthetic-gamma", *counts,
                                         "--expected-models", "synthetic-alpha,synthetic-beta,synthetic-gamma")
        self.assertNotIn("unexpected model", error)
        self.assert_audit_failed("unexpected model synthetic-beta", *counts, "--expected-models", "synthetic-alpha")

    def test_status_must_agree_with_functional_verdict_in_both_directions(self):
        self.write_summary(self.status_report())
        for index, status in ((1, "wrong_answer"), (2, "pass")):
            with self.subTest(status=status):
                shutil.copyfile(FIXTURE / STATUS_TRACE, self.raw / STATUS_TRACE)
                rows = self.read_trace(STATUS_TRACE)
                rows[index]["score"]["status"] = status
                self.write_trace(STATUS_TRACE, rows)
                self.assert_audit_failed("score.status disagrees with functional_pass",
                                         "--trace-glob", STATUS_TRACE)

    def test_missing_status_in_mixed_trace_is_inferred_from_evidence(self):
        self.write_summary(self.status_report())
        rows = self.read_trace(STATUS_TRACE)
        score = rows[2]["score"]
        del score["status"]
        score["execution"]["cpu_limit_s"] = 60
        self.write_trace(STATUS_TRACE, rows)
        result = self.run_audit("--trace-glob", STATUS_TRACE)
        self.assertEqual(result.returncode, 0, result.stderr)

        score["execution"]["wall_s"] = 59
        self.write_trace(STATUS_TRACE, rows)
        self.assert_audit_failed(".timeout_cpu", "--trace-glob", STATUS_TRACE)

    def test_report_compares_nulls_for_missing_measurements_and_no_included_attempts(self):
        shutil.copyfile(FIXTURE / STATUS_TRACE, self.raw / STATUS_TRACE)
        manifest, row = self.read_trace(STATUS_TRACE)[:2]
        manifest["task_ids"] = [row["task"]]
        row["score"] = {"functional_pass": False, "strict_pass": False, "status": "timeout_wall"}
        row["tokens"]["total_tokens"] = None
        row["time"]["wall_s"] = None
        self.write_trace(STATUS_TRACE, [manifest, row])
        report = json.loads(self.bench_report(STATUS_TRACE))
        self.assertIsNone(report["pass_at_1_with_exclusions"])
        self.assertIsNone(report["pass_at_1_with_exclusions_wilson_95"])
        low, high = report["pass_at_1_without_exclusions_wilson_95"]
        self.assertEqual(low, 0)
        self.assertAlmostEqual(high, 0.793450685622763, delta=1e-12)
        self.assertEqual(report["pass_at_1_denominator_with_exclusions"], 0)
        self.assertIsNone(report["tokens"]["total_tokens"])
        self.assertIsNone(report["time"]["total_wall_s"])
        self.write_summary(report)
        result = self.run_audit("--trace-glob", STATUS_TRACE)
        self.assertEqual(result.returncode, 0, result.stderr)

        report["pass_at_1_denominator_with_exclusions"] = None
        self.write_summary(report)
        result = self.run_audit("--trace-glob", STATUS_TRACE)
        self.assertEqual(result.returncode, 0, result.stderr)

        report["pass_at_1_with_exclusions"] = 0.0
        report["tokens"]["total_tokens"] = 12
        report["time"]["total_wall_s"] = 0.1
        self.write_summary(report)
        error = self.assert_audit_failed(".pass_at_1_with_exclusions", "--trace-glob", STATUS_TRACE)
        self.assertIn(".tokens.total_tokens", error)
        self.assertIn(".time.total_wall_s", error)

    def test_expanded_summary_checks_category_statuses_and_model_totals(self):
        report = self.status_report()
        # The expanded exporter does not publish seed summaries.
        report.pop("seed_summary")
        category = {key: value for key, value in report.items() if key not in (
            "errors", "wall_seconds", "length_finishes", "tokens", "time",
        )}
        resource_exit = {"task": "assist-mini/actions/2", "returncode": 137, "wall_s": 60.05,
                         "wall_timeout": False, "status": "timeout_cpu"}
        suite = dict(report, transport_or_runner_errors=report["errors"], categories={"actions": category},
                     resource_limit_exits=[resource_exit], median_response_wall_s=0.100041,
                     median_decode_tokens_s=25)
        model = {"suites": {"assist-mini": suite}, "tokens": report["tokens"], "time": report["time"]}
        summary = {"full_attempts": report["attempted"], "models": {"synthetic": model}}
        self.write_summary(summary)
        result = self.run_audit("--trace-glob", STATUS_TRACE)
        self.assertEqual(result.returncode, 0, result.stderr)

        category["infra_error"] += 1
        model["tokens"] = dict(model["tokens"], total_tokens=0)
        resource_exit["status"] = "oom"
        self.write_summary(summary)
        error = self.assert_audit_failed(".categories.actions.infra_error", "--trace-glob", STATUS_TRACE)
        self.assertIn("models.synthetic.tokens.total_tokens", error)
        self.assertIn(".resource_limit_exits", error)

    def test_all_error_rows_have_null_response_medians(self):
        self.status_report()
        manifest, *rows = self.read_trace(STATUS_TRACE)
        row = rows[2]
        manifest["task_ids"] = [row["task"]]
        self.write_trace(STATUS_TRACE, [manifest, row])
        category = exporter.score_metrics([row])
        suite = dict(category, length_finishes=1, transport_or_runner_errors=1,
                     median_response_wall_s=None, median_decode_tokens_s=None,
                     categories={"actions": category})
        self.write_summary({"full_attempts": 1, "models": {"synthetic": {"suites": {"assist-mini": suite}}}})
        result = self.run_audit("--trace-glob", STATUS_TRACE)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_failed_task_ids_keep_first_failure_order_across_repeats(self):
        self.status_report()
        manifest, first, second, _, _ = self.read_trace(STATUS_TRACE)
        bad = {"functional_pass": False, "strict_pass": False, "status": "wrong_answer"}
        manifest.update(task_ids=[first["task"], second["task"]], repeat=2)
        rows = [first, dict(second, score=bad), dict(first, repeat=1, score=bad),
                dict(second, repeat=1, score=dict(bad, status="format_error"))]
        self.write_trace(STATUS_TRACE, [manifest, *rows])
        category = exporter.score_metrics(rows)
        suite = dict(category, transport_or_runner_errors=0, categories={"actions": category},
                     failed_task_ids=[second["task"], first["task"]],
                     failed_task_statuses={second["task"]: "format_error", first["task"]: "wrong_answer"})
        summary = {"full_attempts": 4, "models": {"synthetic": {"suites": {"assist-mini": suite}}}}
        self.write_summary(summary)
        result = self.run_audit("--trace-glob", STATUS_TRACE)
        self.assertEqual(result.returncode, 0, result.stderr)

        suite["failed_task_ids"].reverse()
        self.write_summary(summary)
        self.assert_audit_failed(".failed_task_ids", "--trace-glob", STATUS_TRACE)

    def test_accepts_actual_exporter_summary_and_checks_its_metrics(self):
        model_name = "synthetic-alpha"
        profile = {"temperature": 0, "seed": 42, "max_tokens": 2048,
                   "chat_template_kwargs": {"enable_thinking": False}}
        suites = {
            "humanevalplus": [("HumanEval/0", None), ("HumanEval/163", None)],
            "bfcl": [("bfcl_simple_python_0", "simple_python"), ("bfcl_multiple_0", "multiple"),
                     ("bfcl_irrelevance_0", "irrelevance")],
            "assist-mini": [("assist-mini/actions/0", "actions")],
        }
        fixture_tasks = {}
        for suite, task_categories in suites.items():
            tasks, rows = [], []
            for task_id, category in task_categories:
                task = {"id": task_id, "messages": [], "source": {"base_input": [[1]], "plus_input": []}}
                if category is not None:
                    task["category"] = category
                tasks.append(task)
                score = {"functional_pass": True, "strict_pass": True, "status": "pass", "input_cases": 1}
                finish = "stop"
                if task_id == "HumanEval/163":
                    score = {"functional_pass": False, "strict_pass": False, "input_cases": 1,
                             "execution": {"returncode": 137, "wall_s": 60.04, "timeout": False}}
                if category == "simple_python":
                    score["strict_pass"] = False
                if category == "multiple":
                    finish = "length"
                    score = {"functional_pass": False, "strict_pass": False, "status": "truncated"}
                response = {
                    "model": "fixture.gguf", "choices": [{"message": {}, "finish_reason": finish}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12,
                              "completion_tokens_details": {"reasoning_tokens": 1}},
                    "timings": {"prompt_ms": 1.234567, "predicted_ms": 10.123456,
                                "predicted_per_second": 20},
                }
                prior_response = response
                if suite == "assist-mini":
                    prior_response = {"usage": {"prompt_tokens": 10}, "timings": {"predicted_ms": 10.123456}}
                account = task_account([turn_account(prior_response, 0.19), turn_account(response, 0.12345)])
                row = dict(type="result", task=task_id, model=model_name, repeat=0, score=score,
                           wall_s=account["time"]["wall_s"], response=response, finish_reason=finish,
                           request=exporter.build_body(model_name, task, profile),
                           tokens=account["tokens"], time=account["time"],
                           request_accounts=account["requests_detail"])
                rows.append(row)
            fixture_tasks[suite] = tasks
            manifest = dict(type="manifest", model=model_name, suite=suite, seed=42, repeat=1,
                            task_ids=[task["id"] for task in tasks], profile=profile,
                            runtime_manifest={"model_file": "fixture.gguf"}, git_commit="fixture",
                            source_sha256="fixture", protocol="fixture", timeout=10)
            self.write_trace(f"{model_name}/full-{suite}.jsonl", [manifest, *rows])
        (self.raw / ALPHA_RESUME).unlink()
        with (patch.object(exporter, "MODELS", (model_name,)),
              patch.object(exporter, "SUITES", {suite: len(tasks) for suite, tasks in fixture_tasks.items()}),
              patch.object(exporter, "load_suite", side_effect=fixture_tasks.__getitem__)):
            summary = exporter.audit(self.raw)
        # The exporter hardcodes the full publication's attempt count.
        summary["full_attempts"] = sum(map(len, fixture_tasks.values()))
        self.write_summary(summary)
        glob = ("--trace-glob", f"{model_name}/*.jsonl")
        result = self.run_audit(*glob)
        self.assertEqual(result.returncode, 0, result.stderr)
        metrics = self.summary_metrics(result.stdout, f"{model_name}/bfcl")
        self.assertEqual(metrics["total_tokens"], 72)
        self.assertAlmostEqual(metrics["predicted_ms"], 60.741)

        model = summary["models"][model_name]
        bfcl = model["suites"]["bfcl"]
        plus = model["suites"]["humanevalplus"]
        simple = bfcl["categories"]["simple_python"]
        multiple = bfcl["categories"]["multiple"]
        self.assertEqual((simple["attempted"], simple["functional"], simple["strict"]), (1, 1, 0))
        self.assertAlmostEqual(simple["functional_wilson_95"][0], 0.206549314377237, delta=1e-12)
        self.assertAlmostEqual(simple["strict_wilson_95"][1], 0.793450685622763, delta=1e-12)
        self.assertEqual(simple["functional_wilson_95"][1], 1.0)
        self.assertEqual(simple["strict_wilson_95"][0], 0.0)
        self.assertEqual(multiple["functional_wilson_95"], simple["strict_wilson_95"])
        self.assertAlmostEqual(plus["functional_wilson_95"][0], 0.094531205734231, delta=1e-12)

        simple["strict_wilson_95"][1] = 0.8
        plus["functional_wilson_95"][0] = 0.1
        self.write_summary(summary)
        error = self.assert_audit_failed(".categories.simple_python.strict_wilson_95[1]", *glob)
        self.assertIn(".suites.humanevalplus.functional_wilson_95[0]", error)
        diffs = [
            (bfcl, "length_finishes", ".suites.bfcl.length_finishes"),
            (bfcl["failed_task_statuses"], "bfcl_multiple_0", ".failed_task_statuses.bfcl_multiple_0"),
            (bfcl["categories"]["multiple"], "truncated", ".categories.multiple.truncated"),
            (bfcl["categories"]["simple_python"], "pass_at_1_with_exclusions",
             ".categories.simple_python.pass_at_1_with_exclusions"),
            (plus["resource_limit_exits"][0], "status", ".resource_limit_exits"),
        ]
        for label, group in (("", model), (".suites.bfcl", bfcl)):
            for section in ("tokens", "time"):
                for key in group[section]:
                    diffs.append((group[section], key, f"models.{model_name}{label}.{section}.{key}"))
        for obj, key, _ in diffs:
            obj[key] = 999 if obj[key] != 999 else 998
        self.write_summary(summary)
        error = self.assert_audit_failed(".length_finishes", *glob)
        for _, _, path in diffs:
            self.assertIn(path, error)

    def test_mutating_published_counters_categories_or_sums_fails_with_diff(self):
        for keys in (
            ("full_attempts",),
            ("models", "synthetic-alpha", "bfcl_common_60"),
            ("models", "synthetic-alpha", "time", "median_wall_s"),
            ("models", "synthetic-alpha", "time", "decode_per_solved_task_s"),
            ("models", "synthetic-alpha", "tokens", "tokens_per_solved_task"),
            ("models", "synthetic-alpha", "suites", "humanevalplus", "tokens", "prompt_tokens_total"),
            ("models", "synthetic-alpha", "suites", "humanevalplus", "time", "total_wall_s"),
            ("models", "synthetic-alpha", "suites", "bfcl", "categories", "parallel_multiple", "functional"),
            *(("models", "synthetic-alpha", "suites", "humanevalplus", field) for field in (
                "attempted", "functional", "strict", "truncated", "transport_or_runner_errors",
                "median_decode_tokens_s",
            )),
        ):
            with self.subTest(field=".".join(keys)):
                summary = json.loads((FIXTURE / "SUMMARY.json").read_text())
                obj = summary
                for key in keys[:-1]:
                    obj = obj[key]
                obj[keys[-1]] += 1
                self.write_summary(summary)
                error = self.assert_audit_failed(".".join(keys))
                self.assertIn("published", error)
                self.assertIn("recomputed", error)

    def test_published_bfcl_protocol_must_match_the_manifests(self):
        summary = json.loads((FIXTURE / "SUMMARY.json").read_text())
        summary["models"]["synthetic-alpha"]["bfcl_protocol"] = "bfcl-native-tool-calls-ast-v2"
        self.write_summary(summary)
        self.assert_audit_failed("models.synthetic-alpha.bfcl_protocol: published")

    def test_published_file_hash_detects_raw_changes_with_unchanged_metrics(self):
        trace = self.raw / ALPHA_RESUME
        trace.write_text(trace.read_text().replace("Synthetic response.", "Changed synthetic response."))
        self.assert_audit_failed("models.synthetic-alpha.suites.humanevalplus.provenance")

    def test_flipped_raw_verdict_fails_unchanged_summary_without_provenance(self):
        name = "synthetic-alpha/full-bfcl.jsonl"
        summary = json.loads(self.summary.read_text())
        del summary["models"]["synthetic-alpha"]["suites"]["bfcl"]["provenance"]
        self.write_summary(summary)
        rows = self.read_trace(name)
        row = next(row for row in rows[1:] if row["score"]["strict_pass"])
        row["score"].update(functional_pass=False, strict_pass=False)
        self.write_trace(name, rows)
        self.assert_audit_failed("models.synthetic-alpha.suites.bfcl.functional")

    def test_published_provenance_is_checked_against_each_manifest(self):
        for key, value in (
            ("attempted", 999), ("git_commit", "mutated"), ("source_sha256", "mutated"),
            ("protocol", "mutated"), ("request_timeout_s", 900),
            ("profile", {"seed": 999}), ("runtime", {"size_bytes": 5678}),
        ):
            with self.subTest(field=key):
                summary = json.loads((FIXTURE / "SUMMARY.json").read_text())
                sources = summary["models"]["synthetic-alpha"]["suites"]["humanevalplus"]["provenance"]
                sources[1][key] = value
                self.write_summary(summary)
                self.assert_audit_failed(f"models.synthetic-alpha.suites.humanevalplus.provenance[1].{key}")

        summary = json.loads((FIXTURE / "SUMMARY.json").read_text())
        sources = summary["models"]["synthetic-alpha"]["suites"]["humanevalplus"]["provenance"]
        sources.reverse()
        self.write_summary(summary)
        result = self.run_audit()
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_missing_required_metric_and_extra_model_are_detected(self):
        summary = json.loads(self.summary.read_text())
        del summary["models"]["synthetic-alpha"]["suites"]["bfcl"]["strict"]
        summary["models"]["invented"] = summary["models"]["synthetic-beta"]
        self.write_summary(summary)
        error = self.assert_audit_failed("models.synthetic-alpha.suites.bfcl.strict")
        self.assertIn("models.invented", error)

    def test_completed_models_must_match_traces(self):
        summary = json.loads(self.summary.read_text())
        summary["completed_models"] = ["synthetic-alpha"]
        self.write_summary(summary)
        self.assert_audit_failed("completed_models")

    def test_duplicate_published_json_key_cannot_hide_changed_counter(self):
        summary = self.summary.read_text()
        self.summary.write_text(summary.replace('"full_attempts": 24',
                                                '"full_attempts": 25, "full_attempts": 24'))
        self.assert_audit_failed("duplicate JSON key 'full_attempts'")

    def test_drop_raw_result_fails_expected_id_coverage(self):
        manifest, first, second = self.read_trace(ALPHA_RESUME)
        self.write_trace(ALPHA_RESUME, [manifest, second])
        self.assert_audit_failed(f"missing task={first['task']}")

    def test_wrong_id_with_unchanged_attempt_count_fails_manifest_membership(self):
        rows = self.read_trace(ALPHA_RESUME)
        rows[1]["task"] = "HumanEval/unexpected"
        self.write_trace(ALPHA_RESUME, rows)
        self.assert_audit_failed("HumanEval/unexpected")

    def test_result_after_stop_is_rejected(self):
        rows = self.read_trace(ALPHA_RESUME)
        self.write_trace(ALPHA_RESUME, [*rows[:2], {"type": "stop"}, rows[2]])
        self.assert_audit_failed(f"{ALPHA_RESUME}:4: record after stop")

    def test_unrecognized_category_task_ids_fail(self):
        for suite, invalid in (("bfcl", "bfcl_unknown_1"), ("assist-mini", "assist-mini/unknown")):
            with self.subTest(suite=suite):
                name = f"synthetic-alpha/full-{suite}.jsonl"
                manifest, first, *rows = self.read_trace(name)
                manifest["task_ids"] = [invalid if task == first["task"] else task for task in manifest["task_ids"]]
                self.write_trace(name, [manifest, dict(first, task=invalid), *rows])
                self.assert_audit_failed(f"unrecognized {'BFCL' if suite == 'bfcl' else suite} task ID {invalid!r}",
                                         "--trace-glob", name)

    def test_well_formed_bfcl_and_assist_task_ids_outside_the_expected_selection_fail(self):
        for suite, invalid in (("bfcl", "bfcl_simple_python_999"), ("assist-mini", "assist-mini/live_read/999")):
            with self.subTest(suite=suite):
                name = f"synthetic-alpha/full-{suite}.jsonl"
                manifest, first, *rows = self.read_trace(name)
                expected = self.root / "tasks.json"
                expected.write_text(json.dumps({suite: manifest["task_ids"]}))
                manifest["task_ids"] = [invalid if task == first["task"] else task for task in manifest["task_ids"]]
                self.write_trace(name, [manifest, dict(first, task=invalid), *rows])
                self.assert_audit_failed(f"unexpected task IDs: {invalid}", "--trace-glob", name,
                                         "--expected-tasks", str(expected))

    def test_non_objects_under_models_or_suites_are_rejected(self):
        for key_path in (("models",), ("models", "synthetic-alpha"),
                         ("models", "synthetic-alpha", "suites"),
                         ("models", "synthetic-alpha", "suites", "humanevalplus")):
            for value in (None, 10, []):
                with self.subTest(path=key_path, value=value):
                    summary = json.loads((FIXTURE / "SUMMARY.json").read_text())
                    parent = summary
                    for key in key_path[:-1]:
                        parent = parent[key]
                    parent[key_path[-1]] = value
                    self.write_summary(summary)
                    self.assert_audit_failed(f"{'.'.join(key_path)} must be an object")

    def test_duplicate_raw_result_across_files_fails_identity_check(self):
        self.write_trace("duplicate.jsonl", self.read_trace(ALPHA_RESUME))
        self.assert_audit_failed("duplicate attempt")

    def test_duplicate_request_seed_with_distinct_sampling_seeds_fails(self):
        task = self.write_two_seed_trace((7, 7), (8, 7))
        self.assert_audit_failed(
            f"{ALPHA_HUMANEVAL}:3: task={task} repeat=0 request.seed=7, planned seed=8",
            "--trace-glob", ALPHA_HUMANEVAL,
        )

    def test_distinct_request_seeds_that_do_not_match_the_plan_fail(self):
        task = self.write_two_seed_trace((7, 7), (8, 9))
        self.assert_audit_failed(
            f"{ALPHA_HUMANEVAL}:3: task={task} repeat=0 request.seed=9, planned seed=8",
            "--trace-glob", ALPHA_HUMANEVAL,
        )

    def test_request_seed_must_equal_the_row_sampling_seed(self):
        task = self.write_two_seed_trace((8, 7), (7, 8))
        self.assert_audit_failed(
            f"{ALPHA_HUMANEVAL}:2: task={task} repeat=0 request.seed=7, planned seed=8",
            "--trace-glob", ALPHA_HUMANEVAL,
        )

    def test_valid_two_seed_run_passes(self):
        self.write_two_seed_trace((7, 7), (8, 8))
        result = self.run_audit("--trace-glob", ALPHA_HUMANEVAL)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Audit passed for 2 attempts", result.stdout)

    def test_matching_request_and_row_seeds_outside_manifest_fail(self):
        task = self.write_two_seed_trace((7, 7), (9, 9))
        error = self.assert_audit_failed(
            f"{ALPHA_HUMANEVAL}:3: task={task} repeat=0 request.seed=9, sampling_seed=9",
            "--trace-glob", ALPHA_HUMANEVAL,
        )
        self.assertIn("sampling_seeds=[7, 8]", error)

    def test_multiple_sampling_seeds_require_a_row_sampling_seed(self):
        task = self.write_two_seed_trace((7, 7), (8, 8))
        rows = self.read_trace(ALPHA_HUMANEVAL)
        del rows[2]["sampling_seed"]
        self.write_trace(ALPHA_HUMANEVAL, rows)
        error = self.assert_audit_failed(
            f"{ALPHA_HUMANEVAL}:3: task={task} repeat=0 request.seed=8, sampling_seed=<missing>",
            "--trace-glob", ALPHA_HUMANEVAL,
        )
        self.assertIn("sampling_seeds=[7, 8]", error)

    def test_single_sampling_seed_is_used_when_the_row_omits_it(self):
        manifest, row, *_ = self.read_trace(ALPHA_HUMANEVAL)
        manifest.update(task_ids=[row["task"]], sampling_seeds=[7])
        row["request"]["seed"] = 7
        self.write_trace(ALPHA_HUMANEVAL, [manifest, row])
        self.summary.write_text(self.bench_report(ALPHA_HUMANEVAL))
        result = self.run_audit("--trace-glob", ALPHA_HUMANEVAL)
        self.assertEqual(result.returncode, 0, result.stderr)

        row["request"]["seed"] = 42
        self.write_trace(ALPHA_HUMANEVAL, [manifest, row])
        self.assert_audit_failed(
            f"{ALPHA_HUMANEVAL}:2: task={row['task']} repeat=0 request.seed=42, planned seed=7",
            "--trace-glob", ALPHA_HUMANEVAL,
        )

    def test_request_seed_must_be_a_json_integer(self):
        manifest, row, *_ = self.read_trace(ALPHA_HUMANEVAL)
        manifest.update(task_ids=[row["task"]], sampling_seeds=[1])
        for request, recorded in (
            ({}, "<missing>"),
            ({"seed": None}, "None"),
            ({"seed": True}, "True"),
            ({"seed": 1.0}, "1.0"),
            ({"seed": "1"}, "'1'"),
        ):
            with self.subTest(request=request):
                self.write_trace(ALPHA_HUMANEVAL, [manifest, dict(row, request=request)])
                self.summary.write_text(self.bench_report(ALPHA_HUMANEVAL))
                self.assert_audit_failed(
                    f"{ALPHA_HUMANEVAL}:2: task={row['task']} repeat=0 "
                    f"request.seed={recorded}, planned seed=1",
                    "--trace-glob", ALPHA_HUMANEVAL,
                )

    def test_legacy_request_seed_must_match_the_fallback(self):
        manifest, row, *_ = self.read_trace(ALPHA_HUMANEVAL)
        del manifest["sampling_seeds"]
        manifest["task_ids"] = [row["task"]]
        # The legacy client sent `{"seed": 42, **profile}`, whatever the manifest `seed`.
        for profile, planned, wrong, selection_seed in (
            ({"seed": 0}, 0, 42, 42), ({}, 42, 7, 42), ({}, 42, 7, 7), ({"seed": 0}, 0, 7, 7),
        ):
            with self.subTest(profile=profile, manifest_seed=selection_seed):
                manifest["profile"] = profile
                manifest["seed"] = selection_seed
                row["request"]["seed"] = planned
                self.write_trace(ALPHA_HUMANEVAL, [manifest, row])
                self.summary.write_text(self.bench_report(ALPHA_HUMANEVAL))
                result = self.run_audit("--trace-glob", ALPHA_HUMANEVAL)
                self.assertEqual(result.returncode, 0, result.stderr)

                row["request"]["seed"] = wrong
                self.write_trace(ALPHA_HUMANEVAL, [manifest, row])
                self.assert_audit_failed(
                    f"{ALPHA_HUMANEVAL}:2: task={row['task']} repeat=0 "
                    f"request.seed={wrong}, planned seed={planned}",
                    "--trace-glob", ALPHA_HUMANEVAL,
                )

    def test_legacy_request_without_seed_fails(self):
        manifest, row, *_ = self.read_trace(ALPHA_HUMANEVAL)
        del manifest["sampling_seeds"]
        manifest["task_ids"] = [row["task"]]
        del row["request"]["seed"]
        self.write_trace(ALPHA_HUMANEVAL, [manifest, row])
        self.summary.write_text(self.bench_report(ALPHA_HUMANEVAL))
        self.assert_audit_failed(
            f"{ALPHA_HUMANEVAL}:2: task={row['task']} repeat=0 request.seed=<missing>, planned seed=42",
            "--trace-glob", ALPHA_HUMANEVAL,
        )

    def test_transport_error_request_seed_is_checked(self):
        manifest, row, *_ = self.read_trace(ALPHA_HUMANEVAL)
        manifest.update(task_ids=[row["task"]], sampling_seeds=[7])
        row = {
            "type": "result", "model": row["model"], "task": row["task"], "repeat": 0,
            "sampling_seed": 7, "request": {"seed": 7}, "error": "Synthetic transport failure",
            "wall_s": 0.1,
        }
        self.write_trace(ALPHA_HUMANEVAL, [manifest, row])
        self.summary.write_text(self.bench_report(ALPHA_HUMANEVAL))
        result = self.run_audit("--trace-glob", ALPHA_HUMANEVAL)
        self.assertEqual(result.returncode, 0, result.stderr)

        row["request"]["seed"] = 8
        self.write_trace(ALPHA_HUMANEVAL, [manifest, row])
        self.assert_audit_failed(
            f"{ALPHA_HUMANEVAL}:2: task={row['task']} repeat=0 request.seed=8, planned seed=7",
            "--trace-glob", ALPHA_HUMANEVAL,
        )

    def test_missing_repeat_fails_coverage(self):
        manifest, row, _ = self.read_trace(ALPHA_HUMANEVAL)
        manifest.update(task_ids=[row["task"]], repeat=2)
        self.write_trace("first.jsonl", [manifest, row, dict(row, repeat=1)])
        self.write_summary({
            "attempted": 2, "functional": 2, "strict": 2, "truncated": 0,
            "errors": 0, "wall_seconds": 0.2,
        })
        result = self.run_audit("--trace-glob", "*.jsonl")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.write_trace("first.jsonl", [manifest, row])
        self.assert_audit_failed("repeat=1 seed=42", "--trace-glob", "*.jsonl")

    def test_manifests_with_different_seeds_or_profiles_fail(self):
        rows = self.read_trace(ALPHA_RESUME)
        for key, value in (("seed", 99), ("profile", {"temperature": 1})):
            with self.subTest(key=key):
                self.write_trace(ALPHA_RESUME, [dict(rows[0], **{key: value}), *rows[1:]])
                self.assert_audit_failed(f"manifest {key}", "--trace-glob", "synthetic-alpha/full-humanevalplus*.jsonl")

    def test_resume_manifest_cannot_extend_the_original_even_if_coverage_matches(self):
        manifest, first, second = self.read_trace(ALPHA_RESUME)
        original, _, _ = self.read_trace(ALPHA_HUMANEVAL)
        extra = "HumanEval/999"
        manifest["task_ids"] = [*original["task_ids"], extra]
        self.write_trace(ALPHA_RESUME, [manifest, first, second, dict(first, task=extra)])
        self.assert_audit_failed("resume manifest task_ids outside original")

    def test_creation_times_identify_original_when_resume_sorts_first(self):
        original = self.read_trace(ALPHA_HUMANEVAL)
        resume = self.read_trace(ALPHA_RESUME)
        resume[0]["created_utc"] = "2026-01-02T00:00:00+00:00"
        self.write_trace("z-original.jsonl", original)
        self.write_trace("a-resume.jsonl", resume)
        self.write_summary({
            "attempted": 3, "functional": 2, "strict": 1, "truncated": 1,
            "errors": 0, "wall_seconds": 0.6,
        })
        result = self.run_audit("--trace-glob", "*.jsonl")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_independent_coverage_requires_expected_tasks_and_counts(self):
        self.summary.write_text(self.bench_report(BETA_HUMANEVAL))
        manifest, skipped, *rows = self.read_trace(BETA_HUMANEVAL)
        ids = manifest["task_ids"]
        expected = self.root / "tasks.json"
        expected.write_text(json.dumps({"humanevalplus": ids}))
        glob = ("--trace-glob", BETA_HUMANEVAL)
        tasks = ("--expected-tasks", str(expected))
        counts = ("--expected-counts", "humanevalplus=3")
        result = self.run_audit(*glob, *tasks, *counts)
        self.assertEqual(result.returncode, 0, result.stderr)

        extra = "HumanEval/999"
        manifest["task_ids"] = [extra, *ids[1:]]
        self.write_trace(BETA_HUMANEVAL, [manifest, dict(skipped, task=extra), *rows])
        error = self.assert_audit_failed(f"missing task IDs: {ids[0]}", *glob, *tasks)
        self.assertIn(f"unexpected task IDs: {extra}", error)

        manifest["task_ids"] = ids[1:]
        self.write_trace(BETA_HUMANEVAL, [manifest, *rows])
        self.summary.write_text(self.bench_report(BETA_HUMANEVAL))
        result = self.run_audit(*glob)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_audit_failed("expected 3 distinct tasks, found 2", *glob, *counts)

    def test_independent_coverage_detects_entire_missing_suite(self):
        self.summary.write_text(self.bench_report(BETA_HUMANEVAL))
        self.assert_audit_failed("missing expected suite bfcl", "--trace-glob", BETA_HUMANEVAL,
                                 "--expected-counts", "humanevalplus=3,bfcl=6")

    def test_strict_pass_requires_functional_pass(self):
        rows = self.read_trace(ALPHA_RESUME)
        rows[1]["score"].update(strict_pass=True, functional_pass=False)
        self.write_trace(ALPHA_RESUME, rows)
        self.assert_audit_failed("strict pass without functional pass")

    def test_finish_reason_length_requires_failure(self):
        rows = self.read_trace(ALPHA_RESUME)
        rows[2]["score"]["functional_pass"] = True
        self.write_trace(ALPHA_RESUME, rows)
        self.assert_audit_failed("finish_reason=length must fail")

    def test_response_finish_reason_must_match_the_recorded_reason(self):
        rows = self.read_trace(ALPHA_RESUME)
        rows[1]["response"]["choices"][0]["finish_reason"] = "length"
        self.write_trace(ALPHA_RESUME, rows)
        self.assert_audit_failed("finish_reason disagrees with the response")

    def test_scored_result_requires_the_request_and_response_used_for_review(self):
        for field, expected in (
            ("request", "request.seed=<missing>, planned seed=42"),
            ("response", "scored result is missing its response"),
        ):
            with self.subTest(field=field):
                rows = [json.loads(line) for line in (FIXTURE / "raw" / ALPHA_RESUME).read_text().splitlines()]
                del rows[1][field]
                self.write_trace(ALPHA_RESUME, rows)
                self.assert_audit_failed(expected)

    def test_runner_error_can_preserve_a_malformed_server_response(self):
        rows = self.read_trace(BETA_HUMANEVAL)
        row = rows[-2]
        del row["score"]
        row["error"] = "Synthetic timeout contacting the server"
        for response, prompt_tokens in (
            ([], None),
            ({"usage": [], "timings": []}, None),
            ({"usage": {"prompt_tokens": 1, "completion_tokens": -1},
              "timings": {"predicted_ms": "invalid"}}, 24),
        ):
            with self.subTest(response=response):
                row["response"] = response
                self.write_trace(BETA_HUMANEVAL, rows)
                self.summary.write_text(self.bench_report(BETA_HUMANEVAL))
                result = self.run_audit("--trace-glob", BETA_HUMANEVAL, "--sample", "20", "--force")
                self.assertEqual(result.returncode, 0, result.stderr)
                metrics = self.summary_metrics(result.stdout, "synthetic-beta/humanevalplus")
                self.assertEqual(metrics["prompt_tokens"], prompt_tokens)
                self.assertIsNone(metrics["completion_tokens"])
                self.assertIn("Response null\nVerdict", self.audit_md.read_text())
                self.assertIn(row["error"], self.audit_md.read_text())

    def test_malformed_jsonl_fails_with_source_location_and_empty_selection_fails(self):
        trace = self.raw / ALPHA_RESUME
        trace.write_text(trace.read_text() + "{broken\n")
        self.assert_audit_failed(f"{ALPHA_RESUME}:4")
        self.assert_audit_failed("no JSONL files", "--trace-glob", "missing*.jsonl")

    def test_sample_per_suite_is_seeded_and_includes_excerpts_and_checkboxes(self):
        self.audit_md.write_text("old sample")
        result = self.run_audit("--sample", "2")
        self.assertEqual(result.returncode, 3, result.stderr)
        self.assertIn("Aggregate audit passed. Sample write failed", result.stderr)
        self.assertIn("AUDIT.md already exists", result.stderr)
        self.assertEqual(self.audit_md.read_text(), "old sample")
        self.assertFalse(self.signoff.exists())
        result = self.run_audit("--sample", "2", "--sample-seed", "17", "--force")
        self.assertEqual(result.returncode, 0, result.stderr)
        original = self.audit_md.read_text()
        sections = original.split("\n## ")[1:]
        self.assertEqual(len(sections), 3)
        for section in sections:
            self.assertEqual(section.count("\n### "), 2)
            self.assertEqual(section.count("- [ ] Confirm verdict"), 2)
            self.assertIn("Synthetic prompt", section)
            self.assertIn("Request", section)
            self.assertIn("Response", section)
            self.assertIn("Verdict", section)
            self.assertIn(".jsonl:", section)
        result = self.run_audit("--sample", "2", "--sample-seed", "17", "--force")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.audit_md.read_text(), original)
        result = self.run_audit("--sample", "2", "--sample-seed", "18", "--force")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotEqual(self.sampled_identities(self.audit_md.read_text()),
                            self.sampled_identities(original))

    def test_sample_signoff_hashes_and_keys_match_local_review(self):
        trace = self.raw / ALPHA_HUMANEVAL
        result = self.run_audit("--sample", "2", "--sample-seed", "17")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = self.audit_md.read_text()
        self.assertIn(str(self.raw), report)
        self.assertIn(ALPHA_HUMANEVAL, report)
        self.assertIn(sha256(trace.read_bytes()).hexdigest(), report)
        signoff = json.loads(self.signoff.read_text())
        self.assertEqual(signoff["auditor_script_sha256"], sha256(SCRIPT.read_bytes()).hexdigest())
        self.assertCountEqual(signoff["trace_file_sha256s"], [
            sha256(path.read_bytes()).hexdigest() for path in self.raw.rglob("*.jsonl")
        ])
        self.assertEqual(signoff["sample_seed"], 17)
        self.assertEqual(signoff["sample_size_per_suite"], 2)
        self.assertEqual(signoff["aggregate_audit_result"], "passed")
        self.assertEqual([{key: value for key, value in case.items() if key != "review"}
                          for case in signoff["sampled_attempts"]], [
            json.loads(line.removeprefix("Identity ")) for line in self.sampled_identities(report)
        ])
        for key in signoff["sampled_attempts"]:
            self.assertEqual(set(key), {"model", "suite", "task", "repeat", "sampling_seed", "review"})
            self.assertIsNone(key.pop("review"))
        self.assertEqual(signoff["summary_sha256"], sha256(self.summary.read_bytes()).hexdigest())
        for field in ("expected_tasks_sha256", "expected_counts", "expected_models"):
            self.assertIsNone(signoff[field])
        for field in ("reviewer", "date", "matched", "discrepant"):
            self.assertIsNone(signoff[field])
        self.assertNotIn("Synthetic prompt", self.signoff.read_text())
        self.assertNotIn(str(self.raw), self.signoff.read_text())

    def test_sample_uses_request_sampling_seeds_and_excerpts_assistant_message(self):
        manifest, row, *_ = self.read_trace(ALPHA_HUMANEVAL)
        manifest.update(task_ids=[row["task"]], sampling_seeds=[7, 8])
        choices = row["response"]["choices"]
        choices[0]["message"].update(content="Synthetic answer marker", tool_calls=[{"id": "synthetic_call"}])
        row["request"]["messages"][-1]["content"] = "Long prompt " * 300
        row["response"] = {"echoed_prompt": "Long echo " * 300, "choices": choices}
        rows = [dict(row, sampling_seed=seed, request=dict(row["request"], seed=seed)) for seed in (7, 8)]
        self.write_trace("sample.jsonl", [manifest, *rows])
        self.summary.write_text(self.bench_report("sample.jsonl"))
        result = self.run_audit("--trace-glob", "sample.jsonl", "--sample", "2")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = self.audit_md.read_text()
        self.assertIn('Response content "Synthetic answer marker"', report)
        self.assertIn('Response tool_calls [{"id": "synthetic_call"}]', report)
        self.assertNotIn("Long echo", report)
        signoff = json.loads(self.signoff.read_text())
        self.assertCountEqual([key["sampling_seed"] for key in signoff["sampled_attempts"]], [7, 8])
        self.assertNotIn("Synthetic answer marker", self.signoff.read_text())

    def test_sample_write_error_reports_aggregate_success_and_preserves_review(self):
        self.audit_md.write_text("previous local review")
        self.signoff.write_text('{"reviewer": "previous reviewer"}')
        replace = Path.replace

        def fail_before_signoff(path, target):
            if target == self.signoff:
                raise OSError("synthetic disk error")
            return replace(path, target)

        stderr = StringIO()
        with (patch.object(Path, "replace", fail_before_signoff),
              patch.object(sys, "argv", [str(SCRIPT), "--input-root", str(self.raw),
                                         "--summary", str(self.summary), "--sample", "2", "--force"]),
              patch.object(sys, "stdout", StringIO()), patch.object(sys, "stderr", stderr)):
            status = auditor.main()
        self.assertEqual(status, 3)
        self.assertIn("Aggregate audit passed. Sample write failed: synthetic disk error", stderr.getvalue())
        self.assertEqual(self.audit_md.read_text(), "previous local review")
        self.assertEqual(self.signoff.read_text(), '{"reviewer": "previous reviewer"}')

    def test_adding_an_earlier_suite_does_not_change_later_suite_sample(self):
        summary = json.loads(self.summary.read_text())
        all_suites = self.run_audit("--sample", "3", "--sample-seed", "17")
        self.assertEqual(all_suites.returncode, 0, all_suites.stderr)
        original = self.sampled_identities(self.audit_md.read_text().split("\n## humanevalplus\n")[1])
        for model in summary["models"].values():
            plus = model["suites"]["humanevalplus"]
            model["suites"] = {"humanevalplus": plus}
            del model["bfcl_common_60"]
            del model["bfcl_protocol"]
            for section in ("tokens", "time"):
                model[section] = plus[section]
        summary["full_attempts"] = 6
        self.write_summary(summary)
        reduced = self.run_audit("--sample", "3", "--sample-seed", "17", "--force",
                                 "--trace-glob", "*/full-humanevalplus*.jsonl")
        self.assertEqual(reduced.returncode, 0, reduced.stderr)
        self.assertEqual(self.sampled_identities(self.audit_md.read_text()), original)

    def test_sample_caps_at_available_cases_and_failed_audit_preserves_review(self):
        result = self.run_audit("--sample", "20")
        self.assertEqual(result.returncode, 0, result.stderr)
        sample = self.audit_md.read_text()
        self.assertEqual(sample.count("- [ ] Confirm verdict"), 24)
        self.assertIn("Sampling seed `42`", sample)
        self.assertIn("Synthetic malformed answer.", sample)
        signoff = self.signoff.read_text()
        self.write_summary({"models": {}})
        self.assert_audit_failed("full_attempts", "--sample", "1", "--force")
        self.assertEqual(self.audit_md.read_text(), sample)
        self.assertEqual(self.signoff.read_text(), signoff)

    # The committed results/public-20261107/SUMMARY.json predates WOR-292: it has no
    # status columns, tokens/time sections or failed_task_statuses, and its
    # "truncated" is the finish_reason=length count.
    LEGACY_SUITE_KEYS = (
        "attempted", "functional", "strict", "truncated", "transport_or_runner_errors",
        "median_response_wall_s", "median_decode_tokens_s", "categories", "provenance",
        "failed_task_ids", "resource_limit_exits",
    )

    def legacy_expanded_summary(self):
        summary = json.loads((FIXTURE / "SUMMARY.json").read_text())
        for model in summary["models"].values():
            model.pop("tokens")
            model.pop("time")
            for name, suite in model["suites"].items():
                suite["truncated"] = suite["length_finishes"]
                model["suites"][name] = {key: suite[key] for key in self.LEGACY_SUITE_KEYS if key in suite}
                model["suites"][name]["categories"] = {
                    category: {key: counts[key] for key in ("attempted", "functional", "strict")}
                    for category, counts in suite["categories"].items()
                }
        return summary

    def add_legacy_resource_exit(self, summary):
        """Use a legacy resume manifest and publish exit 137 without a status."""
        trace = self.raw / ALPHA_RESUME
        old_digest = sha256(trace.read_bytes()).hexdigest()
        rows = self.read_trace(ALPHA_RESUME)
        del rows[0]["sampling_seeds"]
        failed = next(row for row in rows if row.get("type") == "result" and not row["score"]["functional_pass"])
        failed["score"]["execution"] = {"returncode": 137, "wall_s": 61.5, "timeout": False}
        self.write_trace(ALPHA_RESUME, rows)
        suite = summary["models"]["synthetic-alpha"]["suites"]["humanevalplus"]
        entry = next(item for item in suite["provenance"] if item["result_file_sha256"] == old_digest)
        entry["result_file_sha256"] = sha256(trace.read_bytes()).hexdigest()
        suite["resource_limit_exits"] = [
            {"task": failed["task"], "returncode": 137, "wall_s": 61.5, "wall_timeout": False},
        ]
        return suite

    def test_legacy_expanded_summary_shape_is_verified_and_mutations_fail(self):
        summary = self.legacy_expanded_summary()
        self.add_legacy_resource_exit(summary)
        self.write_summary(summary)
        result = self.run_audit()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("unverified", result.stderr)
        suite = ("models", "synthetic-alpha", "suites", "humanevalplus")
        for keys, change in (
            (suite + ("median_response_wall_s",), lambda value: value + 0.001),
            (suite + ("median_decode_tokens_s",), lambda value: value + 0.001),
            (suite + ("truncated",), lambda value: value + 1),
            (suite + ("resource_limit_exits", 0, "returncode"), lambda value: 139),
            (suite + ("resource_limit_exits", 0, "wall_s"), lambda value: value + 1),
            (("models", "synthetic-alpha", "suites", "bfcl", "categories", "parallel_multiple", "strict"),
             lambda value: value + 1),
            (("models", "synthetic-alpha", "bfcl_common_60"), lambda value: value + 1),
        ):
            with self.subTest(field=".".join(map(str, keys))):
                mutated = json.loads(json.dumps(summary))
                obj = mutated
                for key in keys[:-1]:
                    obj = obj[key]
                obj[keys[-1]] = change(obj[keys[-1]])
                self.write_summary(mutated)
                self.assert_audit_failed(".".join(map(str, keys[:4])))

    def test_every_field_of_the_committed_public_summary_is_verified(self):
        def paths(value, prefix=""):
            if isinstance(value, dict):
                for key, child in value.items():
                    if prefix == "models":
                        key = "<model>"
                    elif prefix.endswith(".suites"):
                        key = "<suite>"
                    elif prefix.endswith(".categories"):
                        key = "<category>"
                    yield from paths(child, f"{prefix}.{key}" if prefix else key)
            elif isinstance(value, list):
                for child in value:
                    yield from paths(child, prefix + "[]")
            else:
                yield prefix

        summary = self.legacy_expanded_summary()
        self.add_legacy_resource_exit(summary)
        verified = set(paths(summary))
        public = json.loads((REPO / "results" / "public-20261107" / "SUMMARY.json").read_text())
        # Runtime and profile fields are compared field by field against each manifest,
        # whatever their names, by test_published_provenance_is_checked_against_each_manifest.
        unchecked = {path for path in paths(public)
                     if path not in verified and ".provenance[].runtime." not in path
                     and ".provenance[].profile." not in path}
        self.assertEqual(unchecked, set())


if __name__ == "__main__":
    unittest.main()
