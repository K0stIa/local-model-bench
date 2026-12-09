# Public and synthetic benchmark protocols

## Scope

- `humanevalplus`: all 164 HumanEval+ v0.1.10 tasks and all 124,253 base/plus input cases, pinned by SHA256. Full functions are requested through chat. The reference and candidate execute in separate bubblewrap processes. The adapted protocol combines base and plus inputs, uses fixed per-task resources and follows the EvalPlus v0.3.1 comparison rules, including the polynomial residual oracle.
- `bfcl`: fixed 100-case stratified BFCL sample. The pinned Python BFCL AST checker scores native tool-call outputs as data. The run records the legacy exact-alternative verdict alongside the AST verdict. See [BFCL protocol](BFCL.md).
- `assist-mini`: 32 local synthetic read-only Home Assistant protocol cases. See [assist-mini](ASSIST_MINI.md). No real house, sensors, tokens, accounts or device actions are used. This is not an official public HA benchmark.

## Validation discoveries

The upstream HumanEval+ OriginFmt export was rejected: it contains fewer inputs than the canonical full format and a malformed special assertion for task 32. Only the canonical input-format file is used. Its complete source hash and license are in `data/humanevalplus/PROVENANCE.json`.

The official Newton reference for HumanEval/32 fails the official polynomial residual tolerance on 7 of its 888 inputs (zero-based combined indices 219, 277, 285, 499, 716, 750 and 794). The grader retains every input and the correct residual oracle. Do not report an all-164 canonical validation pass. Tests independently exercise the residual oracle on simple known polynomials. This known reference defect does not authorize weakening the model's tests.

HumanEval+ requires NumPy; this machine uses system Python 3.12 and NumPy 1.26.4. The existing sandbox's Debian BLAS alternatives links were inaccessible without `/etc`; the sandbox now sets a library path to already-mounted system BLAS/LAPACK directories instead of exposing `/etc`. No credentials or home directory are mounted. The CLI checks NumPy inside the sandbox before submitting any HumanEval+ inference request. Other operating-system layouts must pass this preflight. Launcher startup is distinguished with a pre-execution marker instead of classifying arbitrary candidate stderr as a launcher error.

Each HumanEval+ process gets 60 seconds of CPU time, 90 seconds of wall time and 1 GiB of address space. The extreme Tribonacci inputs and slow canonical solutions have a separate reference budget. Other coding suites retain 5 seconds CPU, 8 seconds wall and 512 MiB. Every candidate retains no network namespace access, read-only system mounts, empty environment apart from explicit safe values, 16 MiB temporary storage, process/file/output limits and fail-closed isolation. This is defense in depth, not a VM or tamper-proof Python grading.

## HumanEval+ reference cache

The first evaluation of a task generates its expected outputs once. Later models and attempts reuse the entry. The default directory is `.cache/humanevalplus/`, which Git ignores. Set `BENCH_HUMANEVALPLUS_CACHE_DIR` to use a different directory or to share entries across worktrees.

`score.reference_cache_key` is the SHA256 of the task ID, dataset file SHA256, grader protocol, cache format version, a digest of the generator code (the value codec and the reference template), the sandbox Python and NumPy versions (probed with the reference launcher and cached for the process), and exact serialized inputs in base-then-plus order. Changing the generator therefore never reuses stale entries. Cache entries hold compressed, type-preserving JSON values. The cache uses a fixed gzip timestamp and verifies a payload checksum on reads. A per-key lock and atomic replacement protect concurrent runs and interrupted writes. The checksum detects corruption but does not authenticate: anyone who can write the cache directory can forge expected outputs, so keep it private to the benchmark user. The default directory must be writable; a read-only checkout makes every HumanEval+ task an `infra_error` (`reference_not_ready`), so set `BENCH_HUMANEVALPLUS_CACHE_DIR` in that case. If the lock is acquired and generation succeeds but writing the entry fails, the current grade uses the validated in-memory payload. Lock files are left in the directory.

The reference process returns compressed values over a pipe with a 128 MiB capture limit (HumanEval/15 is the largest at 46 MB compressed). The host keeps the cache outside bubblewrap. The canonical solution source is supplied only for reference execution.

Grading uses three sandbox runs. The reference run generates (or the cache supplies) the expected values. The candidate run executes the candidate on the inputs and only prints its encoded outputs, as a compressed stream flushed after every input (supported NumPy scalars retain their dtype; subclasses of supported builtins are encoded recursively using their base types, including dictionary keys; NumPy arrays and other unsupported values become a marker that fails the task). The candidate never receives the expected values. If the candidate crashes or times out, the outputs it produced before that are still compared: a wrong answer before the failure is `wrong_answer` (`wrong_before_failure`), as with the earlier in-process comparison that stopped at the first mismatch; otherwise the candidate's own failure status stands. A candidate that finishes all inputs after a mismatch also uses up its remaining CPU before it is judged. The judge first rejects unsupported or mismatched type tags, then applies Python equality for supported values (so `True` equals `1`): a `Decimal`, `Fraction` or `range` result that merely compares equal to the expected value is `wrong_answer`, and an inexact comparison uses EvalPlus's floating-point tolerance rules and requires equal types when entering the tolerance branch. A NumPy `float64` therefore retains its distinction from a Python `float`, and NumPy `float32` does not trigger the implicit tolerance for Python floats.

The candidate's stdout and output chunks share one pipe but have separate caps: 128 MiB for chunk records and 1 MiB for all other stdout. The score keeps the first 16 KB of the candidate's stdout without the chunks. Exceeding either cap records `runtime_error` (`output_limit_exceeded`). CPU, wall and memory limits are unchanged. After the candidate closes stdout, up to 1 s of reaping grace can extend execution beyond the wall limit. A capture I/O failure is `infra_error` (`capture_failed`). A third, judge run receives the expected and produced outputs as read-only files and compares them with the EvalPlus rules; it never executes candidate code. It reads line by line and bounds a candidate line to `8 * len(want) + 65536` bytes, where `want` is the encoded expected line, so a decompression bomb cannot exhaust it. A judge that cannot produce a verdict is `infra_error` with reason `judge_failed`; a successful candidate with no recognized chunks or a matching but incomplete output prefix is `wrong_answer` (`missing_outputs`); invalid base64 or a compressed payload larger than `4 * len(expected) + 2**20` bytes is `wrong_answer` (`invalid_candidate_output`). `score.reference_payload_sha256` identifies the exact compressed reference payload used for scoring.

The sandbox runs `python3 -I`, which ignores `PYTHONHASHSEED`, so each process hashes strings differently. All 163 differential plus-task references were generated twice in separate sandboxes on a cold cache and compared byte for byte: no byte differed. A new reference whose output order depends on iterating a set of strings would show up as a byte difference or an intermittent `wrong_answer`. The value codec accepts builtin float, int, str, bool, None, list, tuple, dict, bytes, set and frozenset. It encodes builtin subclasses as their base types, so a reference can return a set. NumPy string and bytes scalars become builtin `str` and `bytes`; other supported NumPy scalars retain their NumPy type. Unsupported reference outputs are a `reference_failed` `infra_error`. The v3 grading protocol and updated codec digest invalidate older entries. `bench.verify_references` exercises all 163 differential references through this path. `scripts/summarize_expanded.py` requires a single HumanEval+ protocol across all files and models in a summary. Historical v2-only summaries still work.

A candidate can still `import __main__` and change its own harness, but that only changes the outputs it emits: the expected values and the comparison code are never in its process. Tests cover tampering with `__main__.compare`, `decode` and `encode`.

**Margins and pre-warming.** A reference failure (timeout, unwritable cache) is `infra_error` and stops an unattended run (`error_requires_inspection`). Measured on the development host (16 cores, one task at a time), cold generation of the slowest references took 9.8 s (HumanEval/130, the Tribonacci task), 8.8 s (15) and 7.5 s (139) against the 90 s wall / 60 s CPU limits; the slowest candidate-plus-judge grade of a canonical solution was 15 s (HumanEval/130). `docs/humanevalplus-reference-evidence.tsv` lists, for every differential task, the SHA256 of the reference payload and these timings. All 163 payload hashes equal the entries of an independently generated earlier cache. Before the overnight `bench run`, run `python3 -B -m bench warm-cache --suite humanevalplus --limit 164 --seed 42` on the same host. Match the run's limit and task-selection seed (warm-cache defaults to 20 and 42). To share a custom location, set `BENCH_HUMANEVALPLUS_CACHE_DIR` for both commands; warm-cache also accepts `--cache-dir`. It prints per-task outcomes and a timed total, reuses valid entries, and exits 1 if the directory is unwritable or any reference fails. Other suites need no warm-up and exit 0. The harness creates missing cache directories and parents with mode `0700`, requires the cache directory to be owned by the current user and owner-writable, and removes group and world write permissions with a warning. Empty lock files (`*.lock`) remain next to cache entries.

HumanEval/32 uses the polynomial residual oracle and records null values for both `reference_cache_key` and `reference_payload_sha256`. A reference execution failure is `infra_error` with reason `reference_failed`. Its return code, wall time, and timeout are under `score.execution.reference`; candidate resource-exit counts exclude reference failures, including in legacy results with flattened details. An unavailable sandbox or missing or invalid reference data uses `reference_not_ready`.

## Model-free checks

```sh
python3 -B -m unittest discover -s tests -v
python3 -B -m bench.verify_references
python3 -B -m bench list --suite humanevalplus
python3 -B -m bench list --suite bfcl
python3 -B -m bench list --suite assist-mini
```

The reference verifier checks 164 plain HumanEval solutions, all 164 HumanEval+ solutions with the documented HumanEval/32 exception, and nine custom references.

## Compare historical HumanEval+ grades

Pass the original local result JSONL files to replay every stored answer against the current grader. The command uses recorded scores as the baseline and accepts a mix of v1 and v2 traces for the same dataset. It runs no inference and only runs the current grader, so timing differences between machines can appear as grade differences. **No replay of the historical answers has been run yet: it needs the original raw traces.**

```sh
python3 -B -m bench.regrade_humanevalplus path/to/full-humanevalplus*.jsonl > grade-comparison.jsonl
```

Each difference includes the input file, line, task, attempt identifiers and scores with execution diagnostics. Review each difference against the stored answer and record its cause before updating any aggregate. The summary counts comparisons, differences, missing answers and new infrastructure errors. The command exits 0 when it compares at least one answer and fresh grading has no infrastructure errors, even when grades differ. It exits 1 for invalid trace input, zero comparisons or fresh infrastructure errors; invalid CLI usage exits 2. Published aggregates contain no replayable answers.

## Attempt statuses

Every attempt has one `score.status`. The coding graders also retain the sandbox's
`execution.status`, return code, wall timeout flag, wall time, stdout, and stderr.
The sandbox classifies outcomes in this order.

1. A missing sandbox startup marker is `infra_error` with reason `sandbox_not_started`.
   For HumanEval+, a missing `REFERENCE_READY` line is `infra_error` with reason
   `reference_not_ready`. These rules also cover limits reached during setup.
2. An expired sandbox wall timer is `timeout_wall`. Exit code zero and the sandbox completion
   marker together indicate `pass`.
3. `SIGXCPU` is `timeout_cpu`. The report accepts both direct signal return codes and
   bubblewrap's `128 + signal` exit codes. For `SIGKILL` (`-9` or `137`), a Python traceback
   with a memory allocation exception records `oom`. `RLIMIT_CPU` is set with soft = hard, so
   the kernel enforces it with `SIGKILL`. The sandboxed process cannot start threads or
   processes, and the wall timer starts before launch, so CPU time cannot exceed wall time. A
   kill that arrives once wall time has reached the CPU limit (`execution.cpu_limit_s`) is
   `timeout_cpu` with reason `cpu_limit_reached`. Any other kill is `unknown` with reason
   `ambiguous_sigkill`. This is an inference: a kill from the kernel OOM killer or another
   source after that point would also count as `timeout_cpu`. HumanEval+ scores record
   candidate timeouts against the candidate's own budget. Reference timeouts are infrastructure errors.
4. For a Python traceback from exit code 1, `MemoryError` or NumPy's allocation exception is
   `oom`. An `AssertionError` is `wrong_answer`. `SyntaxError`, `IndentationError`, and
   `TabError` are `format_error`. Other candidate failures are `runtime_error`, including
   exit zero without the completion marker.

BFCL and assist-mini use `format_error` for malformed responses and `wrong_answer` for valid
responses that fail the checks. `pass` follows functional grading. The strict pass flag still
records compliance with the requested format. The runner records request and grader failures
as `infra_error` and stops for inspection. A response with `finish_reason=length` receives
`truncated` unless the attempt encountered an infrastructure error.

The CLI report and both aggregate exporters output a count for each status. Counts sum to
`attempted` for the reported run, suite, or category. `length_finishes` counts responses whose
finish reason was `length`, even if their attempt status is `infra_error`.

- `pass_at_1_without_exclusions` divides passes by all attempts.
- `pass_at_1_without_exclusions` is the headline rate. Sandbox CPU and wall timeouts are
  almost always caused by the candidate (an infinite loop or a too-slow algorithm). The
  "with exclusions" rate drops them as well as infrastructure failures, so it is a
  diagnostic, not a ranking metric. See `docs/STATISTICS.md` (WOR-289) for claim scoring.
- `pass_at_1_with_exclusions` divides passes by `pass_at_1_denominator_with_exclusions`, which
  omits `infra_error`, `timeout_cpu`, and `timeout_wall`. `oom`, `truncated`, and `unknown`
  stay in the denominator.
- A zero denominator is reported as JSON `null`. Both rates are fractions from 0 to 1.

Each pass@1 rate has a companion JSON key with the suffix `_wilson_95`.
It contains `[low, high]` or `null` for a zero denominator.
`scripts/summarize_expanded.py` includes these bounds per suite and category,
with `functional_wilson_95` and `strict_wilson_95` based on all attempts in
that suite or category. The fixed 100-case BFCL sample has 20 cases per category.

Use `python3 -m bench report RUN.jsonl --format markdown` to display both pass@1
rates as `p [lo; hi]`. Use
`python3 scripts/summarize_expanded.py --input-root LOCAL_TRACE_ROOT --output REPORT.md --format markdown`
for the suite and category tables. Markdown shows fractions to four decimal
places and uses `n/a` for a zero denominator. Both commands default to JSON.
See the [Wilson score interval method](STATISTICS.md#wilson-score-intervals-for-reported-proportions).

Legacy JSONL uses recorded pass flags, truncation, errors, and available execution evidence
to infer a status. Rows with insufficient evidence count as `unknown`. Legacy HumanEval+ rows
(those with `input_cases`) lack `cpu_limit_s`. They use that grader's fixed 60 s CPU limit, so
the HumanEval/163 exits recorded in `results/public-20261107` (137 at 60.03–60.09 s for
gemma26, laguna, qwen27 and gemma12) are `timeout_cpu`. The expanded
publication audit requires complete, unique task coverage and rejects any row with a
runner or transport error, including recorded `infra_error` rows. The expanded export includes `failed_task_statuses`
and status labels beside recorded resource-limit exits. Replaying the stored responses can provide
fresh execution diagnostics for those attempts.

## Run procedure

Use a dedicated loopback server, one model and one request at a time. Verify production inference is unloaded, and stop only benchmark-owned processes if production becomes resident. Never change Hermes or llama-swap. First run three cases from each suite; only proceed to full runs after transport, schema, sandbox and result-count checks pass. A low functional score is a measurement, not an infrastructure failure.

```sh
python3 -B -m bench run --endpoint http://127.0.0.1:18081/v1 \
  --model MODEL --suite humanevalplus --limit 164 --selection-seed 42 --sampling-seeds 42 \
  --profile profiles/standard-2048.json --runtime-manifest sanitized-runtime.json \
  --timeout 180 --budget 10800 --output LOCAL_RESULTS/full-humanevalplus.jsonl
```

Use `--limit 3` for smoke, `--suite bfcl --limit 100`, and `--suite assist-mini --limit 32`. Profile selection must respect each model's supported native reasoning behavior. The comparison order is Qwen35, Gemma26, Laguna, GPT-OSS. GPT-OSS native low reasoning with 4096 output tokens is a separate compute track from the 2048-token nonthinking models.

The published audit expects selection seed 42, a temperature-0 request seeded with 42, and one attempt per task. For a sampling sweep, use the regular run report and keep the sweep separate from the published control. [Sampling seeds and repeats](../README.md#sampling-seeds-and-repeats)

Record actual GGUF and runtime hashes, runtime version, flags, quantization, context, KV, backend, MTP status, sampling, seed, token budget, reasoning mode, NumPy version and measured total elapsed time. CLI `wall_s` is successful response latency, not total benchmark time including grading. `time.wall_s` is the same latency summed across every request a task makes. `tokens` is copied from response `usage` (null when that object is absent). Prefill and decode seconds come from `timings.prompt_ms` and `timings.predicted_ms` when present. `--estimate-tokens` may add a labeled `/tokenize` estimate; it is not usage and is not included in token totals. Raw outputs stay local; publish only audited aggregates. No new model scores are claimed by this implementation document.

`python3 -m bench report` and `scripts/summarize_expanded.py` report, per suite and per model, total and median tokens per task, total and median task time, and tokens and time per functionally solved task. A missing measurement on any attempt makes that total null. Re-auditing an older trace fills the fields from `usage` and `timings` when those objects were stored. Traces without them stay null and render as `n/a`. Do not backfill published tables with estimates.
