"""Independently check published benchmark counts against local per-case traces."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import random
import re
import signal
from statistics import median
import sys
from tempfile import NamedTemporaryFile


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
OPTIONAL_VERDICTS = STATUS_CLAIMS | {"truncated", "length_finishes"}
COMMON_BFCL = ("simple_python", "multiple", "irrelevance")
BFCL_CATEGORIES = (*COMMON_BFCL, "parallel", "parallel_multiple")
SUM_FIELDS = (
    "wall_seconds", "prompt_tokens", "completion_tokens", "total_tokens",
    "prompt_ms", "predicted_ms",
)
TIME_FIELDS = {
    "wall_seconds", "prompt_ms", "predicted_ms",
    "median_response_wall_s", "median_decode_tokens_s",
}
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
UNORDERED_FIELDS = {"completed_models", "resource_limit_exits", "provenance"}
SOURCE_FIELDS = ("result_file_sha256", "attempted")
SUITES = {"custom", "humaneval", "humanevalplus", "bfcl", "assist-mini"}
MISSING = object()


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
    seed: int
    profile: dict | None
    created_utc: str | None

    def attempt_ids(self):
        return set(product(self.tasks, range(self.repeats), [self.seed]))


@dataclass
class TraceGroup:
    manifests: list[TraceManifest] = field(default_factory=list)
    attempts: dict[tuple[str, int, int], Attempt] = field(default_factory=dict)
    provenance: list[dict] = field(default_factory=list)


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def parse_record(line, source):
    try:
        record = json.loads(line, object_pairs_hook=unique_object)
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
    return model, suite, TraceManifest(path, tasks, repeats, seed, profile, created)


def legacy_status(row, score, source):
    if "error" in row:
        return "infra_error"
    if row.get("finish_reason") == "length" or score.get("truncated"):
        return "truncated"
    if score["functional_pass"]:
        return "pass"

    execution = optional_object(score, "execution", source)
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
        if not isinstance(record.get("request"), dict):
            raise ValueError(f"{source}: scored result is missing its request object")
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
            model, suite, manifest = manifest_plan(parse_record(line, source), name)
            group = groups[model, suite]
            group.manifests.append(manifest)
            seed = manifest.seed
            plan = manifest.attempt_ids()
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
                if record.get("model") != model or not isinstance(task, str) or type(repeat) is not int:
                    raise ValueError(f"{source}: invalid result model, task or repeat")
                identity = task, repeat, seed
                if identity not in plan:
                    raise ValueError(f"{source}: task={task} repeat={repeat} seed={seed} outside manifest")
                if identity in group.attempts:
                    previous = group.attempts[identity].source
                    raise ValueError(f"{source}: duplicate attempt {identity!r}, first seen at {previous}")
                group.attempts[identity] = read_attempt(record, source)
                attempted += 1
            group.provenance.append({"result_file_sha256": digest.hexdigest(), "attempted": attempted})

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
            if part.seed != original.seed:
                diffs.append(f"{path}: {source}: manifest seed {part.seed} differs from {original.seed} in {original.path}")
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


def count_verdicts(attempts):
    attempted = len(attempts)
    counts = Counter(attempt.status for attempt in attempts)
    included = attempted - sum(counts[status] for status in EXCLUDED_STATUSES)
    return {
        "attempted": attempted,
        "functional": sum(attempt.functional for attempt in attempts),
        "strict": sum(attempt.strict for attempt in attempts),
        "length_finishes": sum(attempt.record.get("finish_reason") == "length" for attempt in attempts),
        **{status: counts[status] for status in STATUSES},
        PASS_DENOMINATOR: included,
        "pass_at_1_with_exclusions": counts["pass"] / included if included else None,
        "pass_at_1_without_exclusions": counts["pass"] / attempted if attempted else None,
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
            if wall is not None:
                observations["response_wall_s"].append(wall)
            if rate is not None:
                observations["decode_tokens_s"].append(rate)
        account = attempt.measurements
        for key, value in (
            ("prompt_tokens", account["prompt_tokens"]), ("completion_tokens", account["completion_tokens"]),
            ("total_tokens", account["total_tokens"]),
            ("prompt_ms", account["prefill_s"]), ("predicted_ms", account["decode_s"]),
        ):
            if value is not None:
                observations[key].append(value * 1000 if key.endswith("_ms") else value)

        score = optional_object(row, "score", source)
        execution = optional_object(score, "execution", source)
        if execution.get("returncode") not in (None, 0, 1):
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
        provenance=group.provenance,
    )
    for key in SUM_FIELDS:
        if observations[key]:
            add = sum if key.endswith("_tokens") else math.fsum
            metrics[key] = add(observations[key])
    for key in ("response_wall_s", "decode_tokens_s"):
        series = observations[key]
        metrics[f"median_{key}"] = median(series) if series else None
    return metrics


def compare(path, published, actual, diffs):
    key = path.rsplit(".", 1)[-1]
    if isinstance(published, dict) and isinstance(actual, dict):
        for child in sorted(published.keys() | actual.keys()):
            compare(f"{path}.{child}", published.get(child, MISSING), actual.get(child, MISSING), diffs)
        return
    if key in UNORDERED_FIELDS and isinstance(published, list) and isinstance(actual, list):
        if key == "resource_limit_exits" and not any(
                isinstance(item, dict) and "status" in item for item in published):
            actual = [{name: value for name, value in item.items() if name != "status"} for item in actual]
        equal = sorted(json.dumps(item, sort_keys=True) for item in published) == sorted(
            json.dumps(item, sort_keys=True) for item in actual)
    elif type(published) in (int, float) and type(actual) in (int, float) and (
            key in TIME_FIELDS or key in PASS_RATES):
        tolerance = 1e-12 if key in PASS_RATES else 1e-9
        equal = math.isclose(published, actual, rel_tol=1e-12, abs_tol=tolerance)
    else:
        equal = type(published) is type(actual) and published == actual
    if not equal:
        left = "<missing>" if published is MISSING else repr(published)
        right = "<missing>" if actual is MISSING else repr(actual)
        diffs.append(f"{path}: published {left}, recomputed {right}")


def compare_statuses(path, published, actual, diffs, *, require_truncated=False):
    claims = STATUS_CLAIMS & published.keys()
    modern = bool(claims) or "length_finishes" in published
    if require_truncated or "truncated" in published:
        claims.add("truncated")
    if "length_finishes" in published:
        claims.add("length_finishes")
    for key in sorted(claims):
        declared = published.get(key, MISSING)
        # Older summaries named the raw length count "truncated".
        recomputed = actual["length_finishes" if key == "truncated" and not modern else key]
        if key == PASS_DENOMINATOR and recomputed == 0 and declared is None:
            # Some publication summaries use null for an empty denominator.
            continue
        compare(f"{path}.{key}", declared, recomputed, diffs)


def compare_categories(path, published, actual, diffs):
    if not isinstance(published, dict):
        compare(path, published, actual, diffs)
        return
    for name in sorted(published.keys() | actual.keys()):
        child = f"{path}.{name}"
        declared = published.get(name, MISSING)
        counts = actual.get(name, MISSING)
        if isinstance(declared, dict) and isinstance(counts, dict):
            compare_statuses(child, declared, counts, diffs)
            declared = {key: value for key, value in declared.items() if key not in OPTIONAL_VERDICTS}
        if isinstance(counts, dict):
            counts = {key: counts[key] for key in VERDICT_COUNTS}
        compare(child, declared, counts, diffs)


def complete_stats(values, places=None):
    if not values or None in values:
        return None, None
    total, middle = sum(values), median(values)
    if places is not None:
        return round(total, places), round(middle, places)
    return total, middle


def compare_efficiency(path, published, attempts, diffs):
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
        compare(f"{path}.tokens", published["tokens"], tokens, diffs)
    if "time" in sections:
        timing = {"attempts": len(accounts)}
        for name, per_solved_name, places in TIME_ACCOUNTS:
            values = [account[f"{name}_s"] for account in accounts]
            total, middle = complete_stats([float(v) if v is not None else None for v in values], places)
            timing[f"attempts_with_{name}"] = sum(value is not None for value in values)
            timing[f"total_{name}_s"] = total
            timing[f"median_{name}_s"] = middle
            timing[f"{per_solved_name}_per_solved_task_s"] = per_solved(total)
        compare(f"{path}.time", published["time"], timing, diffs)


def compare_publication(published, metrics, groups):
    diffs = []
    if "models" not in published and "full_attempts" not in published:
        if len(metrics) != 1:
            raise ValueError("a bench report requires exactly one model/suite group")
        (model, suite), actual = next(iter(metrics.items()))
        path = f"{model}/{suite}"
        for key in (*VERDICT_COUNTS, "errors", "wall_seconds"):
            compare(f"{path}.{key}", published.get(key, MISSING), actual.get(key, MISSING), diffs)
        compare_statuses(path, published, actual, diffs, require_truncated=True)
        compare_efficiency(path, published, groups[model, suite].attempts.values(), diffs)
        return diffs

    compare("full_attempts", published.get("full_attempts", MISSING),
            sum(values["attempted"] for values in metrics.values()), diffs)
    models = defaultdict(dict)
    for (model, suite), values in metrics.items():
        models[model][suite] = values
    if "completed_models" in published:
        compare("completed_models", published["completed_models"], list(models), diffs)

    published_models = optional_object(published, "models", "aggregate")
    for model in sorted(published_models.keys() | models.keys()):
        model_path = f"models.{model}"
        if model not in published_models or model not in models:
            compare(model_path, "present" if model in published_models else MISSING,
                    "present" if model in models else MISSING, diffs)
            continue
        published_model = optional_object(published_models, model, "aggregate")
        published_suites = optional_object(published_model, "suites", model_path)
        suites = models[model]
        for suite in sorted(published_suites.keys() | suites.keys()):
            path = f"{model_path}.suites.{suite}"
            if suite not in published_suites or suite not in suites:
                compare(path, "present" if suite in published_suites else MISSING,
                        "present" if suite in suites else MISSING, diffs)
                continue
            declared = optional_object(published_suites, suite, path)
            actual = suites[suite]
            required = (*VERDICT_COUNTS, "transport_or_runner_errors")
            optional = (*SUM_FIELDS, *TIME_FIELDS, "failed_task_ids", "failed_task_statuses", "resource_limit_exits")
            for key in (*required, *sorted(set(optional) & declared.keys())):
                actual_key = "errors" if key == "transport_or_runner_errors" else key
                compare(f"{path}.{key}", declared.get(key, MISSING), actual.get(actual_key, MISSING), diffs)
            compare_statuses(path, declared, actual, diffs, require_truncated=True)
            compare_categories(f"{path}.categories", declared.get("categories", MISSING),
                               actual["categories"], diffs)
            compare_efficiency(path, declared, groups[model, suite].attempts.values(), diffs)
            if "provenance" in declared:
                sources = declared["provenance"]
                if not isinstance(sources, list) or any(not isinstance(item, dict) for item in sources):
                    raise ValueError(f"{path}.provenance must be a list of objects")
                sources = [{key: item[key] for key in SOURCE_FIELDS if key in item} for item in sources]
                compare(f"{path}.provenance", sources, actual["provenance"], diffs)
        model_attempts = (attempt for suite in published_suites if suite in suites
                          for attempt in groups[model, suite].attempts.values())
        compare_efficiency(model_path, published_model, model_attempts, diffs)
        if "bfcl_common_60" in published_model:
            categories = suites.get("bfcl", {}).get("categories", {})
            common = sum(categories[name]["functional"] for name in COMMON_BFCL if name in categories)
            compare(f"{model_path}.bfcl_common_60", published_model["bfcl_common_60"], common, diffs)
    return diffs


def excerpt(data):
    text = json.dumps(data, ensure_ascii=True)
    return text if len(text) <= 1200 else text[:1200] + " ... (see full trace)"


def write_sample(path, groups, count, seed, *, force):
    candidates = defaultdict(list)
    for (model, suite), group in sorted(groups.items()):
        for identity, attempt in sorted(group.attempts.items()):
            candidates[suite].append((model, identity, attempt))

    lines = [
        "# Manual benchmark audit", "",
        f"Sampling seed `{seed}`. Requested {count} attempts per suite.",
        "Open the full trace relative to the input directory before checking a verdict.", "",
    ]
    for suite, cases in sorted(candidates.items()):
        rng = random.Random(f"{seed}:{suite}")
        sample = rng.sample(cases, min(count, len(cases)))
        lines.extend([f"## {suite}", "", f"Selected {len(sample)} of {len(cases)} attempts.", ""])
        for index, (model, (task, repeat, run_seed), attempt) in enumerate(sample, 1):
            row = attempt.record
            verdict = {key: row[key] for key in ("finish_reason", "score", "error") if key in row}
            identity = {"model": model, "task": task, "repeat": repeat, "seed": run_seed}
            lines.extend([
                f"### Case {index}", "",
                "```text",
                f"Identity {excerpt(identity)}",
                f"Source {excerpt(attempt.source)}",
                f"Request {excerpt(row.get('request'))}",
                f"Response {excerpt(row.get('response'))}",
                f"Verdict {excerpt(verdict)}",
                "```", "",
                "- [ ] Confirm verdict against the task and rubric", "",
                "Reviewer notes", "",
            ])

    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            output.write("\n".join(lines))
            output.close()
            if force:
                temporary.replace(path)
            else:
                try:
                    path.hardlink_to(temporary)
                except FileExistsError as exc:
                    raise ValueError(f"{path} already exists. Use --force to replace it.") from exc
        finally:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", required=True, type=Path, help="directory of local JSONL traces")
    parser.add_argument("--summary", required=True, type=Path, help="expanded SUMMARY.json or bench report JSON")
    parser.add_argument("--trace-glob", default="**/*.jsonl", help="trace glob relative to input root")
    parser.add_argument("--expected-tasks", type=Path, help="JSON file mapping each suite to its exact task IDs")
    parser.add_argument("--expected-counts", help="comma-separated suite=N counts of distinct tasks")
    parser.add_argument("--sample", type=int, help="write up to N cases per suite to AUDIT.md beside the summary")
    parser.add_argument("--sample-seed", type=int, default=42, help="manual sample random seed (default: 42)")
    parser.add_argument("--force", action="store_true", help="replace an existing AUDIT.md when sampling")
    args = parser.parse_args()
    if args.sample is not None and args.sample < 1:
        parser.error("--sample must be positive")
    if args.sample is not None and args.summary.name == "AUDIT.md":
        parser.error("summary and AUDIT.md must be different files")

    try:
        expected_tasks = read_expected_tasks(args.expected_tasks)
        expected_counts = parse_expected_counts(args.expected_counts)
        groups = read_traces(args.input_root, args.trace_glob)
        if diffs := coverage_diffs(groups, expected_tasks, expected_counts):
            raise ValueError("\n".join(diffs))
        metrics = {key: summarize(key[1], group) for key, group in groups.items()}
        published = parse_record(args.summary.read_text(encoding="utf-8"), args.summary)
        diffs = compare_publication(published, metrics, groups)
        if diffs:
            raise ValueError("\n".join(diffs))
        if args.sample is not None:
            path = args.summary.with_name("AUDIT.md")
            write_sample(path, groups, args.sample, args.sample_seed, force=args.force)
            print(f"Wrote {path}")
    except (OSError, ValueError, OverflowError) as exc:
        print(f"Audit failed:\n{exc}", file=sys.stderr)
        return 1

    for (model, suite), actual in sorted(metrics.items()):
        output = {key: actual[key] for key in (*COUNTS, "categories", *SUM_FIELDS) if key in actual}
        output["categories"] = {name: {key: counts[key] for key in VERDICT_COUNTS}
                                for name, counts in actual["categories"].items()}
        print(f"{model}/{suite} {json.dumps(output, sort_keys=True)}")
    total = sum(actual["attempted"] for actual in metrics.values())
    print(f"Audit passed for {total} attempts across {len(metrics)} model/suite groups.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
