import ast
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "audit_independent.py"
FIXTURE = REPO / "tests" / "fixtures" / "independent_audit"
ALPHA_HUMANEVAL = "synthetic-alpha/full-humanevalplus.jsonl"
ALPHA_RESUME = "synthetic-alpha/full-humanevalplus-resume.jsonl"
BETA_HUMANEVAL = "synthetic-beta/full-humanevalplus.jsonl"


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

    def summary_metrics(self, stdout, group):
        prefix = group + " "
        line = next(line for line in stdout.splitlines() if line.startswith(prefix))
        return json.loads(line[len(prefix):])

    def sampled_identities(self, report):
        return [line for line in report.splitlines() if line.startswith("Identity ")]

    def test_ast_allows_only_absolute_stdlib_imports(self):
        tree = ast.parse(SCRIPT.read_text(), filename=str(SCRIPT))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                self.assertEqual(node.level, 0)
                modules = [node.module]
            else:
                continue
            for module in modules:
                self.assertIn(module.split(".")[0], sys.stdlib_module_names)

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
        trace = self.raw / BETA_HUMANEVAL
        report = subprocess.run(
            [sys.executable, "-B", "-m", "bench", "report", str(trace)],
            cwd=REPO, capture_output=True, text=True, check=True,
        )
        self.summary.write_text(report.stdout)
        result = self.run_audit("--trace-glob", BETA_HUMANEVAL)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("3 attempts", result.stdout)
        self.assert_audit_failed("requires exactly one model/suite group")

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

    def test_distinct_seeds_and_repeats_are_independent_identities(self):
        manifest, row, _ = self.read_trace(ALPHA_HUMANEVAL)
        manifest.update(task_ids=[row["task"]], repeat=2)
        self.write_trace("first.jsonl", [manifest, row, dict(row, repeat=1)])
        self.write_trace("second.jsonl", [dict(manifest, seed=99, repeat=1), row])
        self.write_summary({
            "attempted": 3, "functional": 3, "strict": 3, "truncated": 0,
            "errors": 0, "wall_seconds": 0.3,
        })
        result = self.run_audit("--trace-glob", "*.jsonl")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.write_trace("first.jsonl", [manifest, row])
        self.assert_audit_failed("repeat=1 seed=42", "--trace-glob", "*.jsonl")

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
                result = self.run_audit("--sample", "20")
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
        result = self.run_audit("--sample", "2", "--sample-seed", "17")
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
        result = self.run_audit("--sample", "2", "--sample-seed", "17")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.audit_md.read_text(), original)
        result = self.run_audit("--sample", "2", "--sample-seed", "18")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotEqual(self.sampled_identities(self.audit_md.read_text()),
                            self.sampled_identities(original))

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
