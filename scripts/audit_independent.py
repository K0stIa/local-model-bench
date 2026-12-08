"""Independently check published benchmark counts against local per-case traces."""

import argparse
from collections import defaultdict
from dataclasses import dataclass, field
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import random
from statistics import median
import sys
from tempfile import NamedTemporaryFile


COUNTS = ("attempted", "functional", "strict", "truncated", "errors")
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
UNORDERED_FIELDS = {"completed_models", "failed_task_ids", "resource_limit_exits", "provenance"}
SOURCE_FIELDS = ("result_file_sha256", "attempted")
SUITES = {"custom", "humaneval", "humanevalplus", "bfcl", "assist-mini"}
MISSING = object()


@dataclass
class Attempt:
    record: dict
    source: str
    functional: bool
    strict: bool
    truncated: bool
    error: bool


@dataclass
class TraceGroup:
    expected: set[tuple[str, int, int]] = field(default_factory=set)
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


def manifest_plan(record, source):
    model, suite = record.get("model"), record.get("suite")
    tasks, repeats, seed = record.get("task_ids"), record.get("repeat"), record.get("seed")
    if record.get("type") != "manifest":
        raise ValueError(f"{source}: first record must be a manifest")
    if not isinstance(model, str) or not model or not isinstance(suite, str) or suite not in SUITES:
        raise ValueError(f"{source}: invalid manifest model or suite")
    if (not isinstance(tasks, list) or not tasks
            or any(not isinstance(task, str) or not task for task in tasks)
            or len(set(tasks)) != len(tasks)):
        raise ValueError(f"{source}: manifest task_ids must be nonempty and unique")
    if type(repeats) is not int or repeats < 1 or type(seed) is not int:
        raise ValueError(f"{source}: invalid manifest repeat or seed")
    return model, suite, seed, set(product(tasks, range(repeats), [seed]))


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
    truncated = record.get("finish_reason") == "length"
    if truncated and functional:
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
    return Attempt(record, source, functional, strict, truncated, error)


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
            manifest = parse_record(line, source)
            model, suite, seed, plan = manifest_plan(manifest, source)
            group = groups[model, suite]
            group.expected.update(plan)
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

    missing = [
        f"{model}/{suite}: missing task={task} repeat={repeat} seed={seed}"
        for (model, suite), group in sorted(groups.items())
        for task, repeat, seed in sorted(group.expected - group.attempts.keys())
    ]
    if missing:
        raise ValueError("\n".join(missing))
    return groups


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
    return {
        "attempted": len(attempts),
        "functional": sum(attempt.functional for attempt in attempts),
        "strict": sum(attempt.strict for attempt in attempts),
    }


def optional_object(record, key, source, *, allow_malformed=False):
    value = record.get(key)
    if isinstance(value, dict):
        return value
    if value is None or allow_malformed:
        return {}
    raise ValueError(f"{source}: {key} must be an object when present")


def summarize(suite, group):
    attempts = list(group.attempts.values())
    categories = defaultdict(list)
    observations = defaultdict(list)
    failures, exits = [], []
    for attempt in attempts:
        row, source = attempt.record, attempt.source
        task = row["task"]
        name = category(suite, task, source)
        if name is not None:
            categories[name].append(attempt)
        if not attempt.functional:
            failures.append(task)

        response = optional_object(row, "response", source, allow_malformed=attempt.error)
        usage = optional_object(response, "usage", source, allow_malformed=attempt.error)
        timings = optional_object(response, "timings", source, allow_malformed=attempt.error)
        values = {"wall_seconds": row.get("wall_s"),
                  "predicted_per_second": timings.get("predicted_per_second")}
        values.update({key: usage.get(key) for key in ("prompt_tokens", "completion_tokens", "total_tokens")})
        values.update({key: timings.get(key) for key in ("prompt_ms", "predicted_ms")})
        for key, value in values.items():
            if value is None:
                continue
            if (type(value) not in (int, float) or not math.isfinite(value) or value < 0
                    or (key.endswith("_tokens") and type(value) is not int)):
                if attempt.error and key != "wall_seconds":
                    continue
                raise ValueError(f"{source}: invalid numeric value for {key}")
            observations[key].append(value)

        score = optional_object(row, "score", source)
        execution = optional_object(score, "execution", source)
        if execution.get("returncode") not in (None, 0, 1):
            exits.append({"task": task, "returncode": execution["returncode"],
                          "wall_s": execution.get("wall_s"), "wall_timeout": execution.get("timeout")})

    metrics = count_verdicts(attempts)
    metrics.update(
        truncated=sum(attempt.truncated for attempt in attempts),
        errors=sum(attempt.error for attempt in attempts),
        categories={name: count_verdicts(rows) for name, rows in categories.items()},
        failed_task_ids=failures,
        resource_limit_exits=exits,
        provenance=group.provenance,
    )
    for key in SUM_FIELDS:
        if observations[key]:
            add = sum if key.endswith("_tokens") else math.fsum
            metrics[key] = add(observations[key])
    for key, series in (("median_response_wall_s", "wall_seconds"),
                        ("median_decode_tokens_s", "predicted_per_second")):
        if observations[series]:
            metrics[key] = median(observations[series])
    return metrics


def compare(path, published, actual, diffs):
    key = path.rsplit(".", 1)[-1]
    if isinstance(published, dict) and isinstance(actual, dict):
        for child in sorted(published.keys() | actual.keys()):
            compare(f"{path}.{child}", published.get(child, MISSING), actual.get(child, MISSING), diffs)
        return
    if key in UNORDERED_FIELDS and isinstance(published, list) and isinstance(actual, list):
        equal = sorted(json.dumps(item, sort_keys=True) for item in published) == sorted(
            json.dumps(item, sort_keys=True) for item in actual)
    elif key in TIME_FIELDS and type(published) in (int, float) and type(actual) in (int, float):
        equal = math.isclose(published, actual, rel_tol=1e-12, abs_tol=1e-9)
    else:
        equal = type(published) is type(actual) and published == actual
    if not equal:
        left = "<missing>" if published is MISSING else repr(published)
        right = "<missing>" if actual is MISSING else repr(actual)
        diffs.append(f"{path}: published {left}, recomputed {right}")


def compare_publication(published, metrics):
    diffs = []
    if "models" not in published and "full_attempts" not in published:
        if len(metrics) != 1:
            raise ValueError("a bench report requires exactly one model/suite group")
        (model, suite), actual = next(iter(metrics.items()))
        for key in (*COUNTS, "wall_seconds"):
            compare(f"{model}/{suite}.{key}", published.get(key, MISSING), actual.get(key, MISSING), diffs)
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
            required = (*COUNTS[:-1], "transport_or_runner_errors", "categories")
            optional = (*SUM_FIELDS, *TIME_FIELDS, "failed_task_ids", "resource_limit_exits")
            for key in (*required, *sorted(set(optional) & declared.keys())):
                actual_key = "errors" if key == "transport_or_runner_errors" else key
                compare(f"{path}.{key}", declared.get(key, MISSING), actual.get(actual_key, MISSING), diffs)
            if "provenance" in declared:
                sources = declared["provenance"]
                if not isinstance(sources, list) or any(not isinstance(item, dict) for item in sources):
                    raise ValueError(f"{path}.provenance must be a list of objects")
                sources = [{key: item[key] for key in SOURCE_FIELDS if key in item} for item in sources]
                compare(f"{path}.provenance", sources, actual["provenance"], diffs)
        if "bfcl_common_60" in published_model:
            categories = suites.get("bfcl", {}).get("categories", {})
            common = sum(categories[name]["functional"] for name in COMMON_BFCL if name in categories)
            compare(f"{model_path}.bfcl_common_60", published_model["bfcl_common_60"], common, diffs)
    return diffs


def excerpt(data):
    text = json.dumps(data, ensure_ascii=True)
    return text if len(text) <= 1200 else text[:1200] + " ... (see full trace)"


def write_sample(path, groups, count, seed):
    candidates = defaultdict(list)
    for (model, suite), group in sorted(groups.items()):
        for identity, attempt in sorted(group.attempts.items()):
            candidates[suite].append((model, identity, attempt))

    rng = random.Random(seed)
    lines = [
        "# Manual benchmark audit", "",
        f"Sampling seed `{seed}`. Requested {count} attempts per suite.",
        "Open the full trace relative to the input directory before checking a verdict.", "",
    ]
    for suite, cases in sorted(candidates.items()):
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
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", required=True, type=Path, help="directory of local JSONL traces")
    parser.add_argument("--summary", required=True, type=Path, help="expanded SUMMARY.json or bench report JSON")
    parser.add_argument("--trace-glob", default="**/*.jsonl", help="trace glob relative to input root")
    parser.add_argument("--sample", type=int, help="write up to N cases per suite to AUDIT.md beside the summary")
    parser.add_argument("--sample-seed", type=int, default=42, help="manual sample random seed (default: 42)")
    args = parser.parse_args()
    if args.sample is not None and args.sample < 1:
        parser.error("--sample must be positive")
    if args.sample is not None and args.summary.name == "AUDIT.md":
        parser.error("summary and AUDIT.md must be different files")

    try:
        groups = read_traces(args.input_root, args.trace_glob)
        metrics = {key: summarize(key[1], group) for key, group in groups.items()}
        published = parse_record(args.summary.read_text(encoding="utf-8"), args.summary)
        diffs = compare_publication(published, metrics)
        if diffs:
            raise ValueError("\n".join(diffs))
        if args.sample is not None:
            path = args.summary.with_name("AUDIT.md")
            write_sample(path, groups, args.sample, args.sample_seed)
            print(f"Wrote {path}")
    except (OSError, ValueError, OverflowError) as exc:
        print(f"Audit failed:\n{exc}", file=sys.stderr)
        return 1

    for (model, suite), actual in sorted(metrics.items()):
        output = {key: actual[key] for key in (*COUNTS, "categories", *SUM_FIELDS) if key in actual}
        print(f"{model}/{suite} {json.dumps(output, sort_keys=True)}")
    total = sum(actual["attempted"] for actual in metrics.values())
    print(f"Audit passed for {total} attempts across {len(metrics)} model/suite groups.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
