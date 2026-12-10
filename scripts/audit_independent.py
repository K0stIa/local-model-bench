"""Independently check published benchmark counts against local per-case traces."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from decimal import Decimal, DecimalException
from hashlib import sha256
from itertools import combinations, product
import json
import math
from pathlib import Path
import random
import re
import signal
from random import Random
from statistics import median, stdev
import sys
from tempfile import TemporaryDirectory


VERDICT_COUNTS = ("attempted", "functional", "strict")
COUNTS = (*VERDICT_COUNTS, "truncated", "errors")
STATUSES = (
    "pass", "wrong_answer", "runtime_error", "timeout_cpu", "timeout_wall", "oom",
    "infra_error", "truncated", "format_error", "unknown",
)
EXCLUDED_STATUSES = ("infra_error", "timeout_cpu", "timeout_wall")
PASS_RATES = {"pass_at_1_without_exclusions", "pass_at_1_with_exclusions"}
PASS_DENOMINATOR = "pass_at_1_denominator_with_exclusions"
STATUS_CLAIMS = (set(STATUSES) - {"truncated"}) | PASS_RATES | {PASS_DENOMINATOR}
WILSON_INTERVALS = {f"{key}_wilson_95" for key in PASS_RATES | {"functional", "strict"}}
OPTIONAL_VERDICTS = STATUS_CLAIMS | WILSON_INTERVALS | {"truncated", "length_finishes"}
COMMON_BFCL = ("simple_python", "multiple", "irrelevance")
BFCL_CATEGORIES = (*COMMON_BFCL, "parallel", "parallel_multiple")
SUM_FIELDS = (
    "wall_seconds", "prompt_tokens", "completion_tokens", "total_tokens",
    "prompt_ms", "predicted_ms",
)
RESPONSE_MEDIANS = {"median_response_wall_s", "median_decode_tokens_s"}
TIME_FIELDS = {"wall_seconds", "prompt_ms", "predicted_ms"}
TOKEN_TOTALS = {
    "prompt_tokens_total": "prompt_tokens",
    "completion_tokens_total": "completion_tokens",
    "reasoning_tokens_total": "reasoning_tokens",
    "total_tokens": "total_tokens",
}
TIME_ACCOUNTS = (("wall", "time", 4), ("prefill", "prefill", 6), ("decode", "decode", 6))
PYTHON_ERRORS = {
    "AssertionError": "wrong_answer",
    "MemoryError": "oom",
    "numpy.core._exceptions._ArrayMemoryError": "oom",
    "numpy._core._exceptions._ArrayMemoryError": "oom",
    "SyntaxError": "format_error",
    "IndentationError": "format_error",
    "TabError": "format_error",
}
MANIFEST_CLAIMS = {
    "git_commit": "git_commit", "source_sha256": "source_sha256", "protocol": "protocol",
    "request_timeout_s": "timeout", "profile": "profile", "runtime": "runtime_manifest",
}
PUBLICATION_METADATA = {"protocol", "raw_traces_published", "pending_models"}
SUITES = {"custom", "humaneval", "humanevalplus", "bfcl", "assist-mini"}
MISSING = object()
LEGACY_SAMPLING_SEED = 42


@dataclass
class Attempt:
    record: dict
    source: str
    functional: bool
    strict: bool
    status: str
    error: bool
    measurements: dict


@dataclass
class TraceManifest:
    path: Path
    tasks: frozenset[str]
    repeats: int
    selection_seed: int
    sampling_seeds: tuple[int, ...]
    profile: dict | None
    created_utc: str | None

    def attempt_ids(self):
        return set(product(self.tasks, range(self.repeats), self.sampling_seeds))


@dataclass
class TraceSource:
    path: Path
    claims: dict


@dataclass
class TraceGroup:
    manifests: list[TraceManifest] = field(default_factory=list)
    attempts: dict[tuple[str, int, int], Attempt] = field(default_factory=dict)
    sources: list[TraceSource] = field(default_factory=list)


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def parse_record(line, source, *, parse_float=float):
    try:
        record = json.loads(line, object_pairs_hook=unique_object, parse_float=parse_float)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{source}: invalid JSON: {exc.msg}") from exc
    except ValueError as exc:
        raise ValueError(f"{source}: {exc}") from exc
    if not isinstance(record, dict):
        raise ValueError(f"{source}: expected a JSON object")
    return record


def task_ids(tasks, source):
    if (not isinstance(tasks, list) or not tasks
            or any(not isinstance(task, str) or not task for task in tasks)
            or len(set(tasks)) != len(tasks)):
        raise ValueError(f"{source}: task IDs must be nonempty and unique")
    return frozenset(tasks)


def manifest_plan(record, path):
    source = f"{path}:1"
    model, suite = record.get("model"), record.get("suite")
    repeats, seed = record.get("repeat"), record.get("seed")
    if record.get("type") != "manifest":
        raise ValueError(f"{source}: first record must be a manifest")
    if not isinstance(model, str) or not model or not isinstance(suite, str) or suite not in SUITES:
        raise ValueError(f"{source}: invalid manifest model or suite")
    tasks = task_ids(record.get("task_ids"), f"{source} manifest task_ids")
    if type(repeats) is not int or repeats < 1 or type(seed) is not int:
        raise ValueError(f"{source}: invalid manifest repeat or seed")
    profile = record.get("profile")
    if profile is not None and not isinstance(profile, dict):
        raise ValueError(f"{source}: invalid manifest profile")
    created = record.get("created_utc")
    if not isinstance(created, str):
        created = None
    legacy_seed = profile.get("seed") if profile is not None else None
    # Legacy clients sent `{"seed": 42, **profile}`. The manifest `seed` only chose
    # the tasks, so it is not the sampling seed.
    sampling_seeds = record.get("sampling_seeds", [LEGACY_SAMPLING_SEED if legacy_seed is None else legacy_seed])
    if (not isinstance(sampling_seeds, list) or not sampling_seeds
            or any(type(value) is not int for value in sampling_seeds)
            or len(set(sampling_seeds)) != len(sampling_seeds)):
        raise ValueError(f"{source}: invalid manifest sampling_seeds")
    return model, suite, TraceManifest(path, tasks, repeats, seed, tuple(sampling_seeds), profile, created)


def is_reference_failure(execution):
    return ("reference" in execution or "reference_status" in execution
            or execution.get("status_reason") in ("reference_failed", "reference_not_ready"))


def legacy_status(row, score, source):
    if "error" in row:
        return "infra_error"
    if row.get("finish_reason") == "length" or score.get("truncated"):
        return "truncated"
    if score["functional_pass"]:
        return "pass"

    execution = optional_object(score, "execution", source)
    if is_reference_failure(execution):
        return "infra_error"
    if execution.get("timeout"):
        return "timeout_wall"
    code = execution.get("returncode")
    if code in (-signal.SIGXCPU, 128 + signal.SIGXCPU):
        return "timeout_cpu"
    killed = code in (-signal.SIGKILL, 128 + signal.SIGKILL)
    stderr = execution.get("stderr")
    if killed or (code == 1 and stderr is not None):
        if stderr is not None and not isinstance(stderr, str):
            raise ValueError(f"{source}: execution stderr must be a string")
        lines = [line for line in (stderr or "").splitlines() if line.strip()]
        frames = [index for index, line in enumerate(lines) if re.match(r'^\s+File ".*", line \d+', line)]
        if frames:
            exception_line = next((line for line in lines[frames[-1] + 1:] if not line[0].isspace()), "")
        else:
            exception_line = lines[0] if lines and not killed else ""
        match = re.match(r"^([A-Za-z_][\w.]*)(?::|$)", exception_line)
        exception_status = PYTHON_ERRORS.get(match[1]) if match else None
        if not killed:
            return exception_status or "runtime_error"
        if exception_status == "oom":
            return "oom"
        cpu_limit = execution.get("cpu_limit_s")
        if cpu_limit is None and "input_cases" in score:
            cpu_limit = 60  # The fixed CPU budget for legacy HumanEval+ traces.
        cpu_limit = measurement(cpu_limit)
        wall = measurement(execution.get("wall_s"))
        return "timeout_cpu" if cpu_limit and wall is not None and wall >= cpu_limit else "unknown"
    return "unknown" if code in (None, 1) else "runtime_error"


def read_attempt(record, source):
    error = "error" in record
    score = record.get("score", {} if error else None)
    if not isinstance(score, dict):
        raise ValueError(f"{source}: result is missing its score")
    functional = score.get("functional_pass", False if error else None)
    strict = score.get("strict_pass", False if error else None)
    if type(functional) is not bool or type(strict) is not bool:
        raise ValueError(f"{source}: pass flags must be booleans")
    if strict and not functional:
        raise ValueError(f"{source}: strict pass without functional pass")
    status = score.get("status")
    if "status" in score:
        if status not in STATUSES:
            raise ValueError(f"{source}: invalid score.status {status!r}")
        if (status == "pass") != functional:
            raise ValueError(f"{source}: score.status disagrees with functional_pass")
    else:
        status = legacy_status(record, score, source)
    if record.get("finish_reason") == "length" and functional:
        raise ValueError(f"{source}: finish_reason=length must fail")
    if error and functional:
        raise ValueError(f"{source}: runner error cannot pass")
    if not error:
        response = record.get("response")
        if not isinstance(response, dict):
            raise ValueError(f"{source}: scored result is missing its response object")
        choices = response.get("choices")
        if (not isinstance(choices, list) or not choices
                or not isinstance(choices[0], dict) or "message" not in choices[0]):
            raise ValueError(f"{source}: scored result is missing its response message")
        if record.get("finish_reason") != choices[0].get("finish_reason"):
            raise ValueError(f"{source}: recorded finish_reason disagrees with the response")
    return Attempt(record, source, functional, strict, status, error, attempt_measurements(record, source))


def read_traces(root, pattern):
    paths = sorted(path for path in root.glob(pattern) if path.is_file() and path.suffix == ".jsonl")
    if not paths:
        raise ValueError(f"no JSONL files under {root} matching {pattern!r}")
    groups = defaultdict(TraceGroup)
    for path in paths:
        name = path.relative_to(root)
        with path.open("rb") as trace:
            source = f"{name}:1"
            line = trace.readline()
            digest = sha256(line)
            manifest_row = parse_record(line, source)
            model, suite, manifest = manifest_plan(manifest_row, name)
            group = groups[model, suite]
            group.manifests.append(manifest)
            plan = manifest.attempt_ids()
            default_seed = manifest.sampling_seeds[0] if len(manifest.sampling_seeds) == 1 else MISSING
            stopped = False
            attempted = 0
            for line_number, line in enumerate(trace, 2):
                digest.update(line)
                source = f"{name}:{line_number}"
                record = parse_record(line, source)
                kind = record.get("type")
                if stopped:
                    raise ValueError(f"{source}: record after stop")
                if kind == "stop":
                    stopped = True
                    continue
                if kind != "result":
                    raise ValueError(f"{source}: expected a result or stop record")
                task, repeat = record.get("task"), record.get("repeat")
                seed = record.get("sampling_seed", default_seed)
                if (record.get("model") != model or not isinstance(task, str)
                        or type(repeat) is not int):
                    raise ValueError(f"{source}: invalid result model, task or repeat")
                request = record.get("request")
                request_seed = request.get("seed", MISSING) if isinstance(request, dict) else MISSING
                identity = task, repeat, seed
                in_plan = type(seed) is int and identity in plan
                if not in_plan or type(request_seed) is not int or request_seed != seed:
                    recorded = "<missing>" if request_seed is MISSING else repr(request_seed)
                    location = f"{source}: task={task} repeat={repeat} request.seed={recorded}"
                    if not in_plan:
                        sampling = "<missing>" if seed is MISSING else repr(seed)
                        raise ValueError(f"{location}, sampling_seed={sampling} (attempt outside manifest "
                                         f"plan with sampling_seeds={list(manifest.sampling_seeds)})")
                    raise ValueError(f"{location}, planned seed={seed} "
                                     "(request.seed must be an integer matching the planned seed)")
                if identity in group.attempts:
                    previous = group.attempts[identity].source
                    raise ValueError(f"{source}: duplicate attempt {identity!r}, first seen at {previous}")
                group.attempts[identity] = read_attempt(record, source)
                attempted += 1
            claims = {"result_file_sha256": digest.hexdigest(), "attempted": attempted}
            claims.update({key: manifest_row[name] for key, name in MANIFEST_CLAIMS.items() if name in manifest_row})
            group.sources.append(TraceSource(name, claims))

    return groups


def read_expected_tasks(path):
    if path is None:
        return {}
    suites = parse_record(path.read_text(encoding="utf-8"), path)
    if not suites or suites.keys() - SUITES:
        raise ValueError(f"{path}: expected a nonempty mapping of suite names to task IDs")
    return {suite: task_ids(ids, f"{path} {suite}") for suite, ids in suites.items()}


def parse_expected_counts(value):
    if value is None:
        return {}
    counts = {}
    for entry in value.split(","):
        suite, _, number = entry.strip().partition("=")
        if suite not in SUITES or suite in counts or not number.isascii() or not number.isdecimal():
            raise ValueError(f"--expected-counts: invalid or duplicate suite=N entry {entry!r}")
        counts[suite] = int(number)
        if counts[suite] < 1:
            raise ValueError(f"--expected-counts: count must be positive for {suite}")
    return counts


def parse_expected_models(value):
    if value is None:
        return None
    models = [name.strip() for name in value.split(",")]
    if not all(models) or len(set(models)) != len(models):
        raise ValueError(f"--expected-models: empty or duplicate model name in {value!r}")
    return sorted(models)


def model_diffs(groups, expected_models):
    actual = {model for model, _ in groups}
    diffs = [f"missing expected model {model}" for model in sorted(set(expected_models) - actual)]
    diffs.extend(f"unexpected model {model}" for model in sorted(actual - set(expected_models)))
    return diffs


def coverage_diffs(groups, expected_tasks, expected_counts):
    diffs = []
    expected_suites = expected_tasks.keys() | expected_counts.keys()
    model_suites = defaultdict(set)
    for (model, suite), group in sorted(groups.items()):
        model_suites[model].add(suite)
        path = f"{model}/{suite}"
        # Expanded runs name the original full-<suite>.jsonl. Other runs can
        # identify it by creation time or, for older manifests, by path order.
        by_time = all(part.created_utc for part in group.manifests)
        original = min(group.manifests, key=lambda part: (
            part.path.name != f"full-{suite}.jsonl", part.created_utc if by_time else "",
        ))
        profile = json.dumps(original.profile, sort_keys=True)
        for part in group.manifests:
            source = f"{part.path}:1"
            if part.selection_seed != original.selection_seed:
                diffs.append(f"{path}: {source}: manifest seed {part.selection_seed} differs from "
                             f"{original.selection_seed} in {original.path}")
            if set(part.sampling_seeds) - set(original.sampling_seeds):
                diffs.append(f"{path}: {source}: manifest sampling_seeds outside original {original.path}")
            if json.dumps(part.profile, sort_keys=True) != profile:
                diffs.append(f"{path}: {source}: manifest profile differs from {original.path}")
            if extra := part.tasks - original.tasks:
                diffs.append(f"{path}: {source}: resume manifest task_ids outside original {original.path}: "
                             + ", ".join(sorted(extra)))
            if part.repeats > original.repeats:
                diffs.append(f"{path}: {source}: manifest repeat exceeds original {original.path}")
        for task, repeat, seed in sorted(original.attempt_ids() - group.attempts.keys()):
            diffs.append(f"{path}: missing task={task} repeat={repeat} seed={seed}")

        actual_tasks = {task for task, _, _ in group.attempts}
        if suite in expected_tasks:
            for label, ids in (("missing", expected_tasks[suite] - actual_tasks),
                               ("unexpected", actual_tasks - expected_tasks[suite])):
                if ids:
                    diffs.append(f"{path}: {label} task IDs: " + ", ".join(sorted(ids)))
        if suite in expected_counts and len(actual_tasks) != expected_counts[suite]:
            diffs.append(f"{path}: expected {expected_counts[suite]} distinct tasks, found {len(actual_tasks)}")

    if expected_suites:
        for model, suites in sorted(model_suites.items()):
            diffs.extend(f"{model}: missing expected suite {suite}" for suite in sorted(expected_suites - suites))
            diffs.extend(f"{model}: unexpected suite {suite}" for suite in sorted(suites - expected_suites))
    return diffs


def category(suite, task, source):
    if suite == "bfcl":
        name, _, index = task.removeprefix("bfcl_").rpartition("_")
        if not task.startswith("bfcl_") or name not in BFCL_CATEGORIES or not index.isdecimal():
            raise ValueError(f"{source}: unrecognized BFCL task ID {task!r}")
        return name
    if suite == "assist-mini":
        parts = task.split("/")
        if len(parts) != 3 or parts[0] != suite or not parts[1] or not parts[2].isdecimal():
            raise ValueError(f"{source}: unrecognized assist-mini task ID {task!r}")
        return parts[1]
    return None


def wilson_95(successes, trials):
    """Recompute the 95% Wilson score interval directly from the raw counts."""
    if not trials:
        return None
    z = 1.959963984540054  # Standard normal 97.5th percentile.
    denominator = trials + z * z
    center = (successes + z * z / 2) / denominator
    radius = z * math.sqrt(successes * (trials - successes) / trials + z * z / 4) / denominator
    low = max(0.0, center - radius) if successes else 0.0
    high = min(1.0, center + radius) if successes < trials else 1.0
    return [low, high]


def count_verdicts(attempts):
    attempted = len(attempts)
    counts = Counter(attempt.status for attempt in attempts)
    included = attempted - sum(counts[status] for status in EXCLUDED_STATUSES)
    functional = sum(attempt.functional for attempt in attempts)
    strict = sum(attempt.strict for attempt in attempts)
    return {
        "attempted": attempted,
        "functional": functional,
        "strict": strict,
        "length_finishes": sum(attempt.record.get("finish_reason") == "length" for attempt in attempts),
        **{status: counts[status] for status in STATUSES},
        PASS_DENOMINATOR: included,
        "pass_at_1_with_exclusions": counts["pass"] / included if included else None,
        "pass_at_1_without_exclusions": counts["pass"] / attempted if attempted else None,
        "pass_at_1_with_exclusions_wilson_95": wilson_95(counts["pass"], included),
        "pass_at_1_without_exclusions_wilson_95": wilson_95(counts["pass"], attempted),
        "functional_wilson_95": wilson_95(functional, attempted),
        "strict_wilson_95": wilson_95(strict, attempted),
    }


def optional_object(record, key, source, *, allow_malformed=False):
    value = record.get(key)
    if isinstance(value, dict):
        return value
    if value is None or allow_malformed:
        return {}
    raise ValueError(f"{source}: {key} must be an object when present")


def measurement(value, *, whole=False):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        return None
    if whole:
        return int(value) if value == int(value) else None
    return value


def attempt_measurements(row, source):
    if "tokens" in row or "time" in row:
        tokens = optional_object(row, "tokens", source, allow_malformed=True)
        timing = optional_object(row, "time", source, allow_malformed=True)
        values = {key: measurement(tokens.get(key), whole=True) for key in TOKEN_TOTALS.values()}
        values.update(wall_s=measurement(timing.get("wall_s", row.get("wall_s"))),
                      prefill_s=measurement(timing.get("prefill_s")),
                      decode_s=measurement(timing.get("decode_s")))
        if values["wall_s"] is not None and measurement(timing.get("grading_s")) is not None:
            values["total_task_s"] = measurement(timing.get("total_task_s"))
        return values

    response = optional_object(row, "response", source, allow_malformed=True)
    usage = optional_object(response, "usage", source, allow_malformed=True)
    timings = optional_object(response, "timings", source, allow_malformed=True)
    values = {key: measurement(usage.get(key), whole=True) for key in TOKEN_TOTALS.values()}
    details = optional_object(usage, "completion_tokens_details", source, allow_malformed=True)
    reasoning = next((count for obj in (details, usage) for key in ("reasoning_tokens", "thinking_tokens")
                      if (count := measurement(obj.get(key), whole=True)) is not None), None)
    values["reasoning_tokens"] = reasoning
    prompt, completion, total = (values[key] for key in ("prompt_tokens", "completion_tokens", "total_tokens"))
    if None not in (prompt, completion, total, reasoning) and total == prompt + completion + reasoning:
        values["completion_tokens"] += reasoning
    values["wall_s"] = measurement(row.get("wall_s"))
    for key, raw_key in (("prefill_s", "prompt_ms"), ("decode_s", "predicted_ms")):
        millis = measurement(timings.get(raw_key))
        values[key] = millis / 1000 if millis is not None else None
    return values


def summarize(suite, group):
    attempts = list(group.attempts.values())
    categories = defaultdict(list)
    observations = defaultdict(list)
    failures, exits = {}, []
    for attempt in attempts:
        row, source = attempt.record, attempt.source
        task = row["task"]
        name = category(suite, task, source)
        if name is not None:
            categories[name].append(attempt)
        if not attempt.functional:
            failures[task] = attempt.status

        wall = measurement(row.get("wall_s"))
        if wall is None and row.get("wall_s") is not None:
            raise ValueError(f"{source}: invalid numeric value for wall_seconds")
        if wall is not None:
            observations["wall_seconds"].append(wall)
        if not attempt.error:
            timings = optional_object(row["response"], "timings", source)
            rate = measurement(timings.get("predicted_per_second"))
            # The exporter takes medians over every response and fails if one lacks a
            # value, so a partial series can never match a published median.
            observations["response_wall_s"].append(wall)
            observations["decode_tokens_s"].append(rate)
        account = attempt.measurements
        for key, value in (
            ("prompt_tokens", account["prompt_tokens"]), ("completion_tokens", account["completion_tokens"]),
            ("total_tokens", account["total_tokens"]),
            ("prompt_ms", account["prefill_s"]), ("predicted_ms", account["decode_s"]),
        ):
            if value is not None:
                observations[key].append(value)

        score = optional_object(row, "score", source)
        execution = optional_object(score, "execution", source)
        if not is_reference_failure(execution) and execution.get("returncode") not in (None, 0, 1):
            exits.append({"task": task, "returncode": execution["returncode"],
                          "wall_s": execution.get("wall_s"), "wall_timeout": execution.get("timeout"),
                          "status": attempt.status})

    metrics = count_verdicts(attempts)
    metrics.update(
        errors=sum(attempt.error for attempt in attempts),
        categories={name: count_verdicts(rows) for name, rows in categories.items()},
        failed_task_ids=list(failures),
        failed_task_statuses=failures,
        resource_limit_exits=exits,
    )
    if observations["wall_seconds"]:
        metrics["wall_seconds"] = math.fsum(observations["wall_seconds"])
    for key in SUM_FIELDS[1:]:
        series = observations[key]
        if not series or len(series) != len(attempts):
            metrics[key] = None
        else:
            metrics[key] = math.fsum(series) * 1000 if key.endswith("_ms") else sum(series)
    for key in ("response_wall_s", "decode_tokens_s"):
        series = observations[key]
        metrics[f"median_{key}"] = median(series) if series and None not in series else None
    return metrics


def check_unverified(path, published, known, diffs, warnings):
    for key in sorted(published.keys() - known):
        report_unverified(f"{path}.{key}" if path else key, published[key], diffs, warnings)


def report_unverified(path, value, diffs, warnings):
    if isinstance(value, dict) and value:
        check_unverified(path, value, set(), diffs, warnings)
    elif isinstance(value, list) and value:
        for index, item in enumerate(value):
            report_unverified(f"{path}[{index}]", item, diffs, warnings)
    elif type(value) in (int, float, Decimal):
        diffs.append(f"{path}: unverified numeric field")
    else:
        warnings.append(f"{path}: unverified field")


def rounded_places(key):
    """Decimal places bench.metrics uses for a published time field, or None."""
    if key.endswith("_per_solved_task_s") or key in ("total_wall_s", "median_wall_s",
                                                            "total_task_s_total", "median_total_task_s"):
        return 4
    if key in ("total_prefill_s", "median_prefill_s", "total_decode_s", "median_decode_s"):
        return 6
    return None


def matches_rounded(published, actual, places):
    """True when the published value is exactly the recomputed value rounded as the exporter does.

    The exporter and the auditor may add the same floats in a different order, so a
    recomputed value within 1e-9 of a rounding midpoint may round either way.
    """
    declared = Decimal(str(published))
    return any(declared == Decimal(str(round(value, places)))
               for value in (actual, actual - 1e-9, actual + 1e-9))


def compare(path, published, actual, diffs, *, warnings=None, rounded_seconds=False):
    key = path.rsplit(".", 1)[-1]
    if actual is MISSING and published is not MISSING and warnings is not None:
        report_unverified(path, published, diffs, warnings)
    if isinstance(published, dict) and isinstance(actual, dict):
        keys = published.keys() | actual.keys()
        if warnings is not None:
            check_unverified(path, published, actual.keys(), diffs, warnings)
            keys = actual.keys()
        for child in sorted(keys):
            compare(f"{path}.{child}", published.get(child, MISSING), actual.get(child, MISSING), diffs,
                    warnings=warnings, rounded_seconds=rounded_seconds)
        return
    if isinstance(published, list) and isinstance(actual, list) and len(published) == len(actual):
        for index, (declared, recomputed) in enumerate(zip(published, actual)):
            compare(f"{path}[{index}]", declared, recomputed, diffs, warnings=warnings)
        return
    places = rounded_places(key) if rounded_seconds else None
    proportion = key in PASS_RATES or key.rpartition("[")[0] in WILSON_INTERVALS
    if places is not None and type(published) in (int, float, Decimal) and type(actual) in (int, float):
        equal = matches_rounded(published, actual, places)
    elif type(published) in (int, float, Decimal) and type(actual) in (int, float) and (
            key in TIME_FIELDS or proportion or key in RESPONSE_MEDIANS):
        tolerance = 1e-12 if proportion else 1e-9
        equal = math.isclose(float(published), actual, rel_tol=1e-12, abs_tol=tolerance)
    elif isinstance(published, Decimal) and type(actual) is float:
        equal = published == Decimal(str(actual))
    else:
        equal = type(published) is type(actual) and published == actual
    if not equal:
        left = str(published) if isinstance(published, Decimal) else repr(published)
        if published is MISSING:
            left = "<missing>"
        right = "<missing>" if actual is MISSING else repr(actual)
        diffs.append(f"{path}: published {left}, recomputed {right}")


def compare_verdict_details(path, published, actual, diffs, *, require_truncated=False):
    claims = STATUS_CLAIMS & published.keys()
    modern = bool(claims) or "length_finishes" in published
    if require_truncated or "truncated" in published:
        claims.add("truncated")
    if "length_finishes" in published:
        claims.add("length_finishes")
    for key in sorted(claims | (WILSON_INTERVALS & published.keys())):
        declared = published.get(key, MISSING)
        # Older summaries named the raw length count "truncated".
        recomputed = actual["length_finishes" if key == "truncated" and not modern else key]
        if key == PASS_DENOMINATOR and recomputed == 0 and declared is None:
            # Some publication summaries use null for an empty denominator.
            continue
        compare(f"{path}.{key}", declared, recomputed, diffs)


def compare_categories(path, published, actual, diffs, warnings):
    if not isinstance(published, dict):
        compare(path, published, actual, diffs)
        return
    for name in sorted(published.keys() | actual.keys()):
        child = f"{path}.{name}"
        declared = published.get(name, MISSING)
        counts = actual.get(name, MISSING)
        if isinstance(declared, dict) and isinstance(counts, dict):
            compare_verdict_details(child, declared, counts, diffs)
            declared = {key: value for key, value in declared.items() if key not in OPTIONAL_VERDICTS}
        if isinstance(counts, dict):
            counts = {key: counts[key] for key in VERDICT_COUNTS}
        compare(child, declared, counts, diffs, warnings=warnings)


def complete_stats(values):
    if not values or None in values:
        return None, None
    return sum(values), median(values)


def compare_efficiency(path, published, attempts, diffs, warnings):
    sections = {"tokens", "time"} & published.keys()
    if not sections:
        return
    attempts = list(attempts)
    accounts = [attempt.measurements for attempt in attempts]
    solved = sum(attempt.functional for attempt in attempts)

    def per_solved(total):
        return round(total / solved, 4) if total is not None and solved else None

    if "tokens" in sections:
        totals = {}
        for key, field in TOKEN_TOTALS.items():
            totals[key], middle = complete_stats([account[field] for account in accounts])
            if field == "total_tokens":
                totals["median_tokens_per_task"] = middle
        with_usage = sum(a["prompt_tokens"] is not None and a["completion_tokens"] is not None for a in accounts)
        tokens = {
            **totals,
            "attempts": len(accounts),
            "attempts_with_usage": with_usage,
            "attempts_missing_usage": len(accounts) - with_usage,
            "attempts_with_reasoning": sum(a["reasoning_tokens"] is not None for a in accounts),
            "tokens_per_solved_task": per_solved(totals["total_tokens"]),
        }
        compare(f"{path}.tokens", published["tokens"], tokens, diffs, warnings=warnings)
    if "time" in sections:
        timing = {"attempts": len(accounts)}
        for name, per_solved_name, places in TIME_ACCOUNTS:
            values = [account[f"{name}_s"] for account in accounts]
            total, middle = complete_stats(values)
            timing[f"attempts_with_{name}"] = sum(value is not None for value in values)
            timing[f"total_{name}_s"] = total
            timing[f"median_{name}_s"] = middle
            # The exporter divides the rounded total by the number of solved tasks.
            timing[f"{per_solved_name}_per_solved_task_s"] = (
                round(float(total), places) / solved if total is not None and solved else None
            )
        task_times = [account.get("total_task_s") for account in accounts]
        total, middle = complete_stats(task_times)
        task_metrics = {
            "total_task_s_total": total,
            "median_total_task_s": middle,
            "attempts_with_total_task": sum(value is not None for value in task_times),
        }
        if isinstance(published["time"], dict) and task_metrics.keys() & published["time"].keys():
            timing.update(task_metrics)
        compare(f"{path}.time", published["time"], timing, diffs, warnings=warnings, rounded_seconds=True)


def required_object(parent, key, path):
    value = parent.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"{path} must be an object")
    return value


def compare_exits(path, published, actual, diffs, warnings):
    if not isinstance(published, list) or any(not isinstance(item, dict) for item in published):
        raise ValueError(f"{path} must be a list of objects")
    fields = {"task", "returncode", "wall_s", "wall_timeout", "status"}
    if not any("status" in item for item in published):
        fields.remove("status")  # Older reports omitted the status on each exit.
    for index, item in enumerate(published):
        check_unverified(f"{path}[{index}]", item, fields, diffs, warnings)

    def ordered(items):
        sort_fields = ("task", "returncode", "status", "wall_timeout", "wall_s")
        return sorted(({key: item[key] for key in fields & item.keys()} for item in items),
                      key=lambda item: tuple(str(item.get(key)) for key in sort_fields))

    compare(path, ordered(published), ordered(actual), diffs)


def compare_provenance(path, published, sources, diffs, warnings):
    if not isinstance(published, list) or any(not isinstance(item, dict) for item in published):
        raise ValueError(f"{path} must be a list of objects")
    required = {"result_file_sha256", "attempted"}
    known = required | MANIFEST_CLAIMS.keys()
    digests = Counter(source.claims["result_file_sha256"] for source in sources)
    actual = {source.claims["result_file_sha256"]: source.claims for source in sources}
    for index, entry in enumerate(published):
        child = f"{path}[{index}]"
        check_unverified(child, entry, known, diffs, warnings)
        digest = entry.get("result_file_sha256")
        if not isinstance(digest, str) or digests[digest] <= 0:
            diffs.append(f"{child}.result_file_sha256: no matching trace for {digest!r}")
            for key in sorted(entry.keys() & (known - {"result_file_sha256"})):
                report_unverified(f"{child}.{key}", entry[key], diffs, warnings)
            continue
        digests[digest] -= 1
        claims = actual[digest]
        keys = required | ((entry.keys() | claims.keys()) & (known - {"runtime"}))
        for key in sorted(keys):
            declared, recomputed = entry.get(key, MISSING), claims.get(key, MISSING)
            compare(f"{child}.{key}", declared, recomputed, diffs)
        if "runtime" in entry:
            runtime = claims.get("runtime", MISSING)
            if isinstance(entry["runtime"], dict) and isinstance(runtime, dict):
                runtime = {key: runtime[key] for key in entry["runtime"].keys() & runtime.keys()}
            compare(f"{child}.runtime", entry["runtime"], runtime, diffs, warnings=warnings)
    for digest, missing in sorted(digests.items()):
        if missing:
            diffs.append(f"{path}: missing {missing} provenance entries for trace {digest}")


def bfcl_protocol(group):
    """The single BFCL grading protocol in a model's manifests, as the exporter publishes it."""
    protocols = {source.claims.get("protocol") for source in group.sources} if group else set()
    if len(protocols) != 1:
        return MISSING if not protocols else sorted(map(str, protocols))
    return protocols.pop()


def seed_summary(attempts):
    """Reconstruct the default report estimator from validated trace identities."""
    counts = defaultdict(Counter)
    passes = defaultdict(Counter)
    for (task, _, seed), attempt in attempts.items():
        if attempt.status not in EXCLUDED_STATUSES:
            counts[seed][task] += 1
            passes[seed][task] += attempt.functional

    def mean(values):
        return math.fsum(values) / len(values)

    tasks = sorted(set().union(*(counter.keys() for counter in counts.values())))
    seed_rates = [{task: passes[seed][task] / n for task, n in counts[seed].items()}
                  for seed in sorted(counts)]
    rates = [mean(list(rates.values())) for rates in seed_rates]
    requested = 2000
    estimates = []
    if tasks:
        rng = Random(0)
        complete = all(len(rates) == len(tasks) for rates in seed_rates)
        if complete:
            cluster_means = {task: mean([rates[task] for rates in seed_rates]) for task in tasks}
        for _ in range(requested):
            draw = rng.choices(tasks, k=len(tasks))
            if complete:
                estimates.append(mean([cluster_means[task] for task in draw]))
            else:
                covered = [[rates[task] for task in draw if task in rates] for rates in seed_rates]
                estimates.append(mean([mean(values) for values in covered if values]))
    interval = None
    if estimates:
        # Inclusive percentile: interpolate at (B - 1) * p, using integer weights.
        estimates.sort()
        interval = []
        for numerator in (1, 39):
            index, remainder = divmod((len(estimates) - 1) * numerator, 40)
            interval.append((estimates[index] * (40 - remainder)
                             + estimates[index + 1] * remainder) / 40)
    return {
        "per_seed": [dict(sampling_seed=seed, pass_at_1=rate, n_tasks=len(counts[seed]))
                     for seed, rate in zip(sorted(counts), rates)],
        "mean": mean(rates) if rates else None,
        "seed_sd": stdev(rates) if len(rates) > 1 else None,
        "seed_range": [min(rates), max(rates)] if len(rates) > 1 else None,
        "n_tasks": len(tasks),
        "n_seeds": len(rates),
        "bootstrap_ci": interval,
        "bootstrap_draws_requested": requested,
        "bootstrap_draws_used": len(estimates),
        "bootstrap_ci_unavailable_reason": None if tasks else "no retained tasks",
        "method": "95% task-cluster percentile bootstrap; seed spread is model noise",
    }


def matrix_attempts(path):
    with Path(path).open(encoding='utf-8') as stream:
        records = [parse_record(line, path) for line in stream if line.strip()]
    manifest = records[0] if records and records[0].get('type') == 'manifest' else {}
    declared = manifest.get('sampling_seeds')
    if declared is None:
        seed = (manifest.get('generation') or {}).get('seed')
        if seed is None:
            seed = (manifest.get('profile') or {}).get('seed')
        declared = None if seed is None else [seed]
    plan = defaultdict(set)
    for entry in manifest.get('attempts', []):
        plan[entry['task'], entry.get('repeat', 0)].add(entry['seed'])
    attempts = {}
    inspection_stop = False
    for row in records:
        if row.get('type') == 'stop':
            inspection_stop |= row.get('reason') == 'error_requires_inspection'
        if row.get('type') != 'result':
            continue
        task, repeat = row['task'], row.get('repeat', 0)
        seed = row.get('sampling_seed')
        if seed is None:
            seed = (row.get('request') or {}).get('seed', row.get('seed'))
        if seed is None:
            choices = plan.get((task, repeat)) or (
                [LEGACY_SAMPLING_SEED] if declared is None else declared)
            if len(choices) != 1:
                raise ValueError(f'{path}: result row is missing its sampling seed')
            seed, = choices
        key = task, repeat, seed
        if key in attempts:
            raise ValueError(f'{path}: duplicate attempt {key!r}')
        score = row.get('score', {})
        status = score.get('status')
        if score.get('budget_interrupted') is True:
            outcome = False
        elif 'status' in score:
            if status not in STATUSES:
                raise ValueError(f'{path}: unknown score.status {status!r}')
            outcome = None if status == 'infra_error' else status == 'pass'
        else:
            outcome = None if row.get('error') is not None else score.get('functional_pass') is True
        attempts[key] = outcome
    if 'attempts' in manifest:
        planned = {(task, repeat, seed) for (task, repeat), seeds in plan.items() for seed in seeds}
    else:
        seeds = declared if declared is not None else ({key[2] for key in attempts} or {LEGACY_SAMPLING_SEED})
        planned = set(product(manifest.get('task_ids', []), range(manifest.get('repeat', 1)), seeds))
    missing = planned - attempts.keys()
    attempts.update(dict.fromkeys(missing, None if inspection_stop else False))
    return attempts, missing if inspection_stop else set(), declared[0] if declared else None


def matrix_votes(left, right, left_unrun, right_unrun):
    # See docs/STATISTICS.md, "Scoring timeouts and infrastructure failures":
    # require matched attempts on every shared seed; an excluded outcome drops
    # the whole task. Inspection stops only exclude keys also planned/seen on the other side.
    left_keys, right_keys = set(left), set(right)
    shared_seeds = {key[2] for key in left_keys} & {key[2] for key in right_keys}
    excluded = set()
    for side, other_keys, unrun in ((left, right_keys, left_unrun), (right, left_keys, right_unrun)):
        for key, outcome in side.items():
            if outcome is None and (key not in unrun or key in other_keys):
                excluded.add(key[0])
    repeats = defaultdict(list)
    for key in left_keys & right_keys:
        task, _, seed = key
        if task not in excluded:
            repeats[task, seed].append((left[key], right[key]))
    coverage = defaultdict(set)
    for task, seed in repeats:
        coverage[task].add(seed)
    votes = {seed: [] for seed in sorted(shared_seeds)}
    for (task, seed), values in repeats.items():
        if coverage[task] == shared_seeds:
            votes[seed].append(tuple(2 * sum(side) > len(values) for side in zip(*values)))
    return votes


# Student t, two-sided 95% (0.975 quantile), NIST/SEMATECH e-Handbook,
# section 1.3.6.7.2, Critical Values of the Student's t Distribution.
T_975 = (
    12.706204736, 4.302652730, 3.182446305, 2.776445105, 2.570581836,
    2.446911851, 2.364624252, 2.306004135, 2.262157163, 2.228138852,
    2.200985160, 2.178812830, 2.160368656, 2.144786688, 2.131449546,
    2.119905299, 2.109815578, 2.100922040, 2.093024054, 2.085963447,
    2.079613845, 2.073873068, 2.068657610, 2.063898562, 2.059538553,
    2.055529439, 2.051830516, 2.048407142, 2.045229642, 2.042272456,
)


def matrix_interval(votes, primary_seed):
    rates = [tuple(sum(side) / len(values) for side in zip(*values))
             for values in votes.values() if values]
    seeds = [seed for seed, values in votes.items() if values]
    n = len(rates)
    if n < 3:
        status = 'not applicable: fewer than 3 retained shared seeds'
    elif n > 31:
        status = 'not recomputed'
    elif not votes.get(primary_seed):
        status = 'not applicable: primary seed has no retained pairs'
    else:
        bounds = []
        for model_rates in zip(*rates):
            sd = stdev(model_rates)
            if not sd:
                return dict(seeds=seeds, status='seed variance not observed', higher=None)
            center = math.fsum(model_rates) / n
            radius = T_975[n - 2] * sd / math.sqrt(n)
            bounds.append((center - radius, center + radius))
        a, b = bounds
        for label, gap in (('a', a[0] - b[1]), ('b', b[0] - a[1])):
            if gap > 1e-14:
                return dict(seeds=seeds, status='separated', higher=label)
        status = 'overlap'
    return dict(seeds=seeds, status=status, higher=None)


def audit_matrix(paths, primary_seed=None):
    """Independently reconstruct the claim matrix from raw JSONL."""
    paths = list(paths)
    if len(paths) < 2:
        raise ValueError('--matrix requires at least two JSONL files')
    runs, models, first_seeds = [], [], set()
    for i, path in enumerate(paths, 1):
        attempts, unrun, first = matrix_attempts(path)
        if first is not None:
            first_seeds.add(first)
        runs.append((attempts, unrun))
        counts = Counter((task, seed) for task, _, seed in attempts)
        if len({seed for _, _, seed in attempts}) > 1 or any(n > 1 for n in counts.values()):
            summary = seed_summary({
                key: Attempt({}, str(path), outcome, outcome, 'pass' if outcome else 'fail', False, {})
                for key, outcome in attempts.items() if outcome is not None
            })
            interval = summary['bootstrap_ci']
            models.append(dict(id=f'M{i}', pass_at_1=summary['mean'], n=summary['n_tasks'],
                               ci=list(interval) if interval is not None else None))
        else:
            retained = [outcome for outcome in attempts.values() if outcome is not None]
            n = len(retained)
            passes = sum(retained)
            interval = wilson_95(passes, n)
            models.append(dict(id=f'M{i}', pass_at_1=passes / n if n else None, n=n,
                               ci=list(interval) if interval is not None else None))
    seeds = {key[2] for attempts, _ in runs for key in attempts}
    if primary_seed is None:
        if len(first_seeds) == 1 and first_seeds <= seeds:
            primary_seed = first_seeds.pop()
        else:
            primary_seed = 42 if 42 in seeds else min(seeds, default=None)
    elif primary_seed not in seeds:
        raise ValueError(f'--primary-seed {primary_seed} is not a sampling seed of any run')

    pairs = []
    for i, j in combinations(range(len(runs)), 2):
        left, left_unrun = runs[i]
        right, right_unrun = runs[j]
        votes = matrix_votes(left, right, left_unrun, right_unrun)
        counts = Counter(votes.get(primary_seed, []))
        n = sum(counts.values())
        b, c = counts[True, False], counts[False, True]
        d = b + c
        p = min(1.0, 2 * sum(math.comb(d, k) for k in range(min(b, c) + 1)) / 2**d)
        total = len({key[0] for key in left.keys() | right.keys()})
        pairs.append(dict(model_a=f'M{i + 1}', model_b=f'M{j + 1}', b=b, c=c, p=p,
                          retained=n, dropped=total - n, incomplete=20 * (total - n) > total,
                          delta_pp=100 * (b - c) / n if n else None,
                          seed_interval=matrix_interval(votes, primary_seed)))
    adjusted = 0.0
    for rank, pair in enumerate(sorted(pairs, key=lambda row: row['p'])):
        adjusted = max(adjusted, min(1.0, (len(pairs) - rank) * pair['p']))
        pair['p_holm'] = adjusted

    standing = {model['id']: dict(id=model['id'], beats=[], loses_to=[],
                                  not_established_vs=[], not_evaluable_vs=[]) for model in models}
    ranking = []
    for pair in pairs:
        a, b = pair['model_a'], pair['model_b']
        interval = pair['seed_interval']
        direction = 'a' if pair['b'] > pair['c'] else 'b'
        if not pair['retained']:
            pair['verdict'] = 'not evaluable'
            relation = 'not_evaluable_vs'
        elif (pair['p_holm'] < 0.05 and interval['status'] not in ('overlap', 'not recomputed')
              and interval['higher'] in (None, direction)):
            pair['verdict'] = 'significant'
            winner, loser = (a, b) if direction == 'a' else (b, a)
            ranking.append(dict(winner=winner, loser=loser, incomplete=pair['incomplete'],
                                dropped=pair['dropped']))
            standing[winner]['beats'].append(loser)
            standing[loser]['loses_to'].append(winner)
            continue
        else:
            pair['verdict'] = 'not established'
            relation = 'not_established_vs'
        standing[a][relation].append(b)
        standing[b][relation].append(a)

    wins_losses = {model: (set(entry['beats']), set(entry['loses_to']))
                   for model, entry in standing.items()}
    neighbors = {model: {other for other in entry['not_established_vs']
                         if wins_losses[model] == wins_losses[other]}
                 for model, entry in standing.items()}
    ties, partial_ties, seen = [], [], set()
    for model in standing:
        if model in seen:
            continue
        component = {model}
        frontier = [model]
        for member in frontier:
            new = neighbors[member] - component
            component.update(new)
            frontier.extend(new)
        seen.update(component)
        if len(component) > 1:
            members = [member for member in standing if member in component]
            if all(len(neighbors[member]) == len(component) - 1 for member in component):
                ties.append(members)
            else:
                links = [[a, b] for a, b in combinations(members, 2) if b in neighbors[a]]
                partial_ties.append(dict(models=members, linked_pairs=links))
    return dict(models=models, primary_seed=primary_seed, pairs=pairs, ranking=ranking,
                standing=list(standing.values()), tie_groups=ties, partial_ties=partial_ties)


def matrix_discrepancies(published, actual):
    """Compare independently audited fields, matching model IDs by input position."""
    diffs = []

    def check(path, declared, recomputed):
        if isinstance(declared, dict) and isinstance(recomputed, dict):
            for key, value in recomputed.items():
                check(f'{path}.{key}' if path else key, declared.get(key, MISSING), value)
        elif isinstance(declared, list) and isinstance(recomputed, list):
            compare(f'{path}.length', len(declared), len(recomputed), diffs)
            for index, (reported, audited) in enumerate(zip(declared, recomputed)):
                check(f'{path}[{index}]', reported, audited)
        elif (path.endswith('.pass_at_1') or '.ci[' in path) and (
            type(declared) in (int, float) and type(recomputed) in (int, float)
        ):
            if not math.isclose(declared, recomputed, rel_tol=1e-12, abs_tol=1e-12):
                compare(path, declared, recomputed, diffs)
        else:
            compare(path, declared, recomputed, diffs)

    check('', published, actual)
    return diffs


def compare_publication(published, metrics, groups, diffs, warnings):
    sections = {"tokens", "time"}
    optional = set(SUM_FIELDS) | RESPONSE_MEDIANS | {"failed_task_ids", "failed_task_statuses"}
    if "models" not in published and "full_attempts" not in published:
        if len(metrics) != 1:
            raise ValueError("a bench report requires exactly one model/suite group")
        (model, suite), actual = next(iter(metrics.items()))
        path = f"{model}/{suite}"
        required = {*VERDICT_COUNTS, "errors", "wall_seconds"}
        for key in sorted(required | (optional & published.keys())):
            compare(f"{path}.{key}", published.get(key, MISSING), actual.get(key, MISSING), diffs)
        compare_verdict_details(path, published, actual, diffs, require_truncated=True)
        attempts = groups[model, suite].attempts
        compare_efficiency(path, published, attempts.values(), diffs, warnings)
        if "seed_summary" in published:
            compare(f"{path}.seed_summary", published["seed_summary"], seed_summary(attempts), diffs)
        check_unverified(path, published, required | optional | OPTIONAL_VERDICTS | sections | {"seed_summary"},
                         diffs, warnings)
        return

    compare("full_attempts", published.get("full_attempts", MISSING),
            sum(values["attempted"] for values in metrics.values()), diffs)
    models = defaultdict(dict)
    for (model, suite), values in metrics.items():
        models[model][suite] = values
    if "completed_models" in published:
        names = published["completed_models"]
        if isinstance(names, list) and all(isinstance(name, str) for name in names):
            names = sorted(names)
        compare("completed_models", names, sorted(models), diffs)
    check_unverified("", published, PUBLICATION_METADATA | {"full_attempts", "completed_models", "models"},
                     diffs, warnings)

    published_models = required_object(published, "models", "models")
    for model in sorted(published_models.keys() | models.keys()):
        model_path = f"models.{model}"
        if model not in published_models or model not in models:
            compare(model_path, "present" if model in published_models else MISSING,
                    "present" if model in models else MISSING, diffs)
            if model in published_models:
                report_unverified(model_path, published_models[model], diffs, warnings)
            continue
        published_model = required_object(published_models, model, model_path)
        published_suites = required_object(published_model, "suites", f"{model_path}.suites")
        check_unverified(model_path, published_model, sections | {"suites", "bfcl_common_60", "bfcl_protocol"},
                         diffs, warnings)
        if "bfcl_protocol" in published_model:
            compare(f"{model_path}.bfcl_protocol", published_model["bfcl_protocol"],
                    bfcl_protocol(groups.get((model, "bfcl"))), diffs)
        suites = models[model]
        for suite in sorted(published_suites.keys() | suites.keys()):
            path = f"{model_path}.suites.{suite}"
            if suite not in published_suites or suite not in suites:
                compare(path, "present" if suite in published_suites else MISSING,
                        "present" if suite in suites else MISSING, diffs)
                if suite in published_suites:
                    report_unverified(path, published_suites[suite], diffs, warnings)
                continue
            declared = required_object(published_suites, suite, path)
            actual = suites[suite]
            required = {*VERDICT_COUNTS, "transport_or_runner_errors"}
            for key in sorted(required | ((optional | {"errors"}) & declared.keys())):
                actual_key = "errors" if key == "transport_or_runner_errors" else key
                compare(f"{path}.{key}", declared.get(key, MISSING), actual.get(actual_key, MISSING), diffs)
            known = required | optional | OPTIONAL_VERDICTS | sections | {
                "categories", "errors", "resource_limit_exits", "provenance",
            }
            check_unverified(path, declared, known, diffs, warnings)
            compare_verdict_details(path, declared, actual, diffs, require_truncated=True)
            compare_categories(f"{path}.categories", declared.get("categories", MISSING),
                               actual["categories"], diffs, warnings)
            compare_efficiency(path, declared, groups[model, suite].attempts.values(), diffs, warnings)
            if "resource_limit_exits" in declared:
                compare_exits(f"{path}.resource_limit_exits", declared["resource_limit_exits"],
                              actual["resource_limit_exits"], diffs, warnings)
            if "provenance" in declared:
                compare_provenance(f"{path}.provenance", declared["provenance"],
                                   groups[model, suite].sources, diffs, warnings)
        model_attempts = (attempt for suite in published_suites if suite in suites
                          for attempt in groups[model, suite].attempts.values())
        compare_efficiency(model_path, published_model, model_attempts, diffs, warnings)
        if "bfcl_common_60" in published_model:
            categories = suites.get("bfcl", {}).get("categories", {})
            common = sum(categories[name]["functional"] for name in COMMON_BFCL if name in categories)
            compare(f"{model_path}.bfcl_common_60", published_model["bfcl_common_60"], common, diffs)


def excerpt(data):
    text = json.dumps(data, ensure_ascii=True)
    return text if len(text) <= 1200 else text[:1200] + " ... (see full trace)"


def assistant_excerpts(row):
    response = row.get("response")
    choices = response.get("choices") if isinstance(response, dict) else None
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        message = choices[0].get("message")
        if isinstance(message, dict):
            return [f"Response {key} {excerpt(message[key])}" for key in ("content", "tool_calls") if key in message]
    return []


def file_sha256(path):
    return None if path is None else sha256(path.read_bytes()).hexdigest()


def write_sample(path, signoff_path, root, groups, count, seed, *, force, inputs):
    for target in (path, signoff_path):
        if target.is_dir():
            raise ValueError(f"{target} is a directory")
        if not force and (target.exists() or target.is_symlink()):
            raise ValueError(f"{target} already exists. Use --force to replace review files.")

    candidates = defaultdict(list)
    for (model, suite), group in sorted(groups.items()):
        for identity, attempt in sorted(group.attempts.items()):
            candidates[suite].append((model, identity, attempt))

    sources = sorted((source for group in groups.values() for source in group.sources),
                     key=lambda source: source.path)
    lines = [
        "# Manual benchmark audit", "",
        f"Input root `{root.resolve()}`.", "",
        f"Sampling seed `{seed}`. Requested {count} attempts per suite.",
        "Open the full trace relative to the input directory before checking a verdict.", "",
        "Trace SHA-256 hashes", "",
        *(f"- `{source.path}` `{source.claims['result_file_sha256']}`" for source in sources),
        "",
    ]
    sampled_attempts = []
    for suite, cases in sorted(candidates.items()):
        rng = random.Random(f"{seed}:{suite}")
        sample = rng.sample(cases, min(count, len(cases)))
        lines.extend([f"## {suite}", "", f"Selected {len(sample)} of {len(cases)} attempts.", ""])
        for index, (model, (task, repeat, sampling_seed), attempt) in enumerate(sample, 1):
            row = attempt.record
            verdict = {key: row[key] for key in ("finish_reason", "score", "error") if key in row}
            identity = {"model": model, "suite": suite, "task": task, "repeat": repeat,
                        "sampling_seed": sampling_seed}
            sampled_attempts.append({**identity, "review": None})
            lines.extend([
                f"### Case {index}", "",
                "```text",
                f"Identity {json.dumps(identity)}",
                f"Source {excerpt(attempt.source)}",
                f"Request {excerpt(row.get('request'))}",
                *(assistant_excerpts(row) or ["Response null"]),
                f"Verdict {excerpt(verdict)}",
                "```", "",
                "- [ ] Confirm verdict against the task and rubric", "",
                "Reviewer notes", "",
            ])

    signoff = {
        "auditor_script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "trace_file_sha256s": sorted(source.claims["result_file_sha256"] for source in sources),
        **inputs,
        "sample_seed": seed,
        "sample_size_per_suite": count,
        "sampled_attempts": sampled_attempts,
        "aggregate_audit_result": "passed",
        "reviewer": None,
        "date": None,
        "matched": None,
        "discrepant": None,
    }
    with TemporaryDirectory(dir=path.parent) as directory:
        draft = Path(directory)
        local, public = draft / path.name, draft / signoff_path.name
        local.write_text("\n".join(lines), encoding="utf-8")
        local.chmod(0o600)
        public.write_text(json.dumps(signoff, indent=2) + "\n", encoding="utf-8")
        previous = draft / "previous"
        if force:
            if path.exists() or path.is_symlink():
                previous.hardlink_to(path)
            local.replace(path)
        else:
            path.hardlink_to(local)
        try:
            if force:
                public.replace(signoff_path)
            else:
                signoff_path.hardlink_to(public)
        except OSError:
            if force and (previous.exists() or previous.is_symlink()):
                previous.replace(path)
            else:
                path.unlink()
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, help="directory of local JSONL traces (legacy mode, required)")
    parser.add_argument("--summary", type=Path, help="expanded SUMMARY.json or bench report JSON (legacy mode, required)")
    parser.add_argument('--matrix', nargs='+', type=Path, metavar='JSONL', help='audit one result file per model')
    parser.add_argument('--primary-seed', type=int, help='override the matrix claim seed')
    parser.add_argument('--report-json', type=Path, help='compare against report-matrix JSON')
    parser.add_argument("--trace-glob", default="**/*.jsonl", help="trace glob relative to input root")
    parser.add_argument("--expected-tasks", type=Path, help="JSON file mapping each suite to its exact task IDs")
    parser.add_argument("--expected-counts", help="comma-separated suite=N counts of distinct tasks")
    parser.add_argument("--expected-models", help="comma-separated model directory names that must be present")
    parser.add_argument("--sample", type=int, help="write AUDIT.md and AUDIT-SIGNOFF.json for up to N cases per suite")
    parser.add_argument("--sample-seed", type=int, default=42, help="manual sample random seed (default: 42)")
    parser.add_argument("--force", action="store_true", help="replace existing review files when sampling")
    args = parser.parse_args()
    if args.matrix is not None:
        if args.input_root is not None or args.summary is not None:
            parser.error('--matrix cannot be combined with --input-root or --summary')
        try:
            matrix = audit_matrix(args.matrix, args.primary_seed)
            print(json.dumps(matrix, indent=2))
            if args.report_json is not None:
                published = parse_record(args.report_json.read_text(encoding='utf-8'), args.report_json)
                diffs = matrix_discrepancies(published, matrix)
                if diffs:
                    print('Matrix discrepancies:\n' + '\n'.join(diffs), file=sys.stderr)
                    return 1
                print('no discrepancies', file=sys.stderr)
        except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
            print(f'Audit failed: {exc}', file=sys.stderr)
            return 1
        return 0
    if args.primary_seed is not None or args.report_json is not None:
        parser.error('--primary-seed and --report-json require --matrix')
    missing = [flag for flag, value in (('--input-root', args.input_root), ('--summary', args.summary))
               if value is None]
    if missing:
        parser.error('the following arguments are required: ' + ', '.join(missing))
    if args.sample is not None and args.sample < 1:
        parser.error("--sample must be positive")
    if args.sample is not None and args.summary.name in {"AUDIT.md", "AUDIT-SIGNOFF.json"}:
        parser.error("summary and review files must be different files")

    warnings = []
    try:
        expected_tasks = read_expected_tasks(args.expected_tasks)
        expected_counts = parse_expected_counts(args.expected_counts)
        groups = read_traces(args.input_root, args.trace_glob)
        diffs = coverage_diffs(groups, expected_tasks, expected_counts)
        expected_models = parse_expected_models(args.expected_models)
        if expected_models is not None:
            diffs.extend(model_diffs(groups, expected_models))
        if diffs:
            raise ValueError("\n".join(diffs))
        if not expected_tasks and not expected_counts:
            warnings.append("task coverage was checked only against the traces' own manifests. "
                            "Pass --expected-tasks or --expected-counts before publishing.")
        if expected_models is None:
            warnings.append("the model list was not checked independently. "
                            "Pass --expected-models before publishing.")
        metrics = {key: summarize(key[1], group) for key, group in groups.items()}
        # Decimal preserves trailing zeros in published timings.
        published = parse_record(args.summary.read_text(encoding="utf-8"), args.summary, parse_float=Decimal)
        diffs = []
        compare_publication(published, metrics, groups, diffs, warnings)
        if diffs:
            raise ValueError("\n".join(diffs))
    except (OSError, ValueError, OverflowError, DecimalException) as exc:
        print(f"Audit failed:\n{exc}", file=sys.stderr)
        return 1
    finally:
        for warning in warnings:
            print(f"Warning: {warning}", file=sys.stderr)

    for (model, suite), actual in sorted(metrics.items()):
        output = {key: actual[key] for key in (*COUNTS, "categories", *SUM_FIELDS) if key in actual}
        output["categories"] = {name: {key: counts[key] for key in VERDICT_COUNTS}
                                for name, counts in actual["categories"].items()}
        print(f"{model}/{suite} {json.dumps(output, sort_keys=True)}")
    total = sum(actual["attempted"] for actual in metrics.values())
    print(f"Audit passed for {total} attempts across {len(metrics)} model/suite groups.")
    if args.sample is not None:
        path = args.summary.with_name("AUDIT.md")
        signoff_path = args.summary.with_name("AUDIT-SIGNOFF.json")
        try:
            inputs = {
                "summary_sha256": file_sha256(args.summary),
                "expected_tasks_sha256": file_sha256(args.expected_tasks),
                "expected_counts": expected_counts or None,
                "expected_models": expected_models,
            }
            write_sample(path, signoff_path, args.input_root, groups, args.sample, args.sample_seed,
                         force=args.force, inputs=inputs)
        except (OSError, ValueError) as exc:
            print(f"Aggregate audit passed. Sample write failed: {exc}", file=sys.stderr)
            return 3
        print(f"Wrote {path} and {signoff_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
