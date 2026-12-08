import ast
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from bench.metrics import task_account, turn_account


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


class IndependentAuditTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.raw = shutil.copytree(FIXTURE / "raw", self.root / "raw")
        self.summary = self.root / "SUMMARY.json"
        shutil.copyfile(FIXTURE / "SUMMARY.json", self.summary)
        self.audit_md = self.root / "AUDIT.md"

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

    def bench_report(self, name):
        return subprocess.run(
            [sys.executable, "-B", "-m", "bench", "report", str(self.raw / name)],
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
        self.assertEqual(metrics["errors"], 1)
        self.assertFalse(self.audit_md.exists())

    def test_optional_token_and_time_sums_and_absent_fields(self):
        name = "synthetic-beta/full-assist-mini.jsonl"
        rows = self.read_trace(name)
        for row in rows[1:]:
            del row["wall_s"]
            row["response"]["usage"] = None
        self.write_trace(name, rows)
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
        self.assertNotIn("wall_seconds", beta)
        self.assertNotIn("prompt_tokens", beta)
        self.assertNotIn("predicted_ms", beta)

    def test_accepts_bench_report_json_for_one_group(self):
        shutil.copyfile(FIXTURE / STATUS_TRACE, self.raw / STATUS_TRACE)
        output = self.bench_report(STATUS_TRACE)
        report = json.loads(output)
        self.assertEqual((report["truncated"], report["length_finishes"]), (1, 2))
        self.assertEqual(report["pass_at_1_without_exclusions"], 0.25)
        self.assertEqual(report["pass_at_1_with_exclusions"], 0.5)
        self.assertEqual(report["pass_at_1_denominator_with_exclusions"], 2)
        self.assertEqual(report["tokens"]["completion_tokens_total"], 18)
        self.assertEqual(report["time"]["total_wall_s"], 1.0255)
        self.summary.write_text(output)
        result = self.run_audit("--trace-glob", STATUS_TRACE)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("4 attempts", result.stdout)
        self.assert_audit_failed("requires exactly one model/suite group")

    def test_accepts_current_and_legacy_reports_for_legacy_trace(self):
        report = json.loads(self.bench_report(BETA_HUMANEVAL))
        self.write_summary(report)
        result = self.run_audit("--trace-glob", BETA_HUMANEVAL)
        self.assertEqual(result.returncode, 0, result.stderr)

        legacy = {key: report[key] for key in (
            "attempted", "functional", "strict", "truncated", "errors", "wall_seconds",
        )}
        self.write_summary(legacy)
        result = self.run_audit("--trace-glob", BETA_HUMANEVAL)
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
            ("models", "synthetic-alpha", "suites", "bfcl", "categories", "parallel_multiple", "functional"),
            *(("models", "synthetic-alpha", "suites", "humanevalplus", field) for field in (
                "attempted", "functional", "strict", "truncated", "transport_or_runner_errors",
                "prompt_tokens", "wall_seconds", "median_decode_tokens_s",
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

    def test_published_file_hash_detects_raw_changes_with_unchanged_metrics(self):
        trace = self.raw / ALPHA_RESUME
        trace.write_text(trace.read_text().replace("Synthetic response.", "Changed synthetic response."))
        self.assert_audit_failed("models.synthetic-alpha.suites.humanevalplus.provenance")

    def test_flipped_raw_verdict_fails_unchanged_summary_without_provenance(self):
        name = "synthetic-alpha/full-bfcl.jsonl"
        rows = self.read_trace(name)
        row = next(row for row in rows[1:] if row["score"]["strict_pass"])
        row["score"].update(functional_pass=False, strict_pass=False)
        self.write_trace(name, rows)
        self.assert_audit_failed("models.synthetic-alpha.suites.bfcl.functional")

    def test_published_per_file_attempt_count_is_checked(self):
        summary = json.loads(self.summary.read_text())
        summary["models"]["synthetic-alpha"]["suites"]["humanevalplus"]["provenance"][0]["attempted"] += 1
        self.write_summary(summary)
        self.assert_audit_failed("models.synthetic-alpha.suites.humanevalplus.provenance")

    def test_missing_required_metric_and_extra_model_are_detected(self):
        summary = json.loads(self.summary.read_text())
        del summary["models"]["synthetic-alpha"]["suites"]["bfcl"]["strict"]
        summary["models"]["invented"] = summary["models"]["synthetic-beta"]
        self.write_summary(summary)
        error = self.assert_audit_failed("models.synthetic-alpha.suites.bfcl.strict")
        self.assertIn("models.invented", error)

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

    def test_duplicate_raw_result_across_files_fails_identity_check(self):
        self.write_trace("duplicate.jsonl", self.read_trace(ALPHA_RESUME))
        self.assert_audit_failed("duplicate attempt")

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
        for field in ("request", "response"):
            with self.subTest(field=field):
                rows = [json.loads(line) for line in (FIXTURE / "raw" / ALPHA_RESUME).read_text().splitlines()]
                del rows[1][field]
                self.write_trace(ALPHA_RESUME, rows)
                self.assert_audit_failed(f"scored result is missing its {field}")

    def test_runner_error_can_preserve_a_malformed_server_response(self):
        rows = self.read_trace(BETA_HUMANEVAL)
        for response, prompt_tokens in (
            ([], 23),
            ({"usage": [], "timings": []}, 23),
            ({"usage": {"prompt_tokens": 1, "completion_tokens": -1},
              "timings": {"predicted_ms": "invalid"}}, 24),
        ):
            with self.subTest(response=response):
                rows[-2]["response"] = response
                self.write_trace(BETA_HUMANEVAL, rows)
                result = self.run_audit("--sample", "20", "--force")
                self.assertEqual(result.returncode, 0, result.stderr)
                metrics = self.summary_metrics(result.stdout, "synthetic-beta/humanevalplus")
                self.assertEqual(metrics["prompt_tokens"], prompt_tokens)
                self.assertEqual(metrics["completion_tokens"], 3)
                self.assertIn(f"Response {json.dumps(response)}\nVerdict", self.audit_md.read_text())

    def test_malformed_jsonl_fails_with_source_location_and_empty_selection_fails(self):
        trace = self.raw / ALPHA_RESUME
        trace.write_text(trace.read_text() + "{broken\n")
        self.assert_audit_failed(f"{ALPHA_RESUME}:4")
        self.assert_audit_failed("no JSONL files", "--trace-glob", "missing*.jsonl")

    def test_sample_per_suite_is_seeded_and_includes_excerpts_and_checkboxes(self):
        self.audit_md.write_text("old sample")
        self.assert_audit_failed("AUDIT.md already exists", "--sample", "2")
        self.assertEqual(self.audit_md.read_text(), "old sample")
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

    def test_adding_an_earlier_suite_does_not_change_later_suite_sample(self):
        summary = json.loads(self.summary.read_text())
        all_suites = self.run_audit("--sample", "3", "--sample-seed", "17")
        self.assertEqual(all_suites.returncode, 0, all_suites.stderr)
        original = self.sampled_identities(self.audit_md.read_text().split("\n## humanevalplus\n")[1])
        for model in summary["models"].values():
            model["suites"] = {"humanevalplus": model["suites"]["humanevalplus"]}
            del model["bfcl_common_60"]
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
        self.assertIn("Synthetic timeout contacting the server", sample)
        self.write_summary({"models": {}})
        self.assert_audit_failed("full_attempts", "--sample", "1")
        self.assertEqual(self.audit_md.read_text(), sample)


if __name__ == "__main__":
    unittest.main()
