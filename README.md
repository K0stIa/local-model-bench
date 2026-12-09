# Local Model Bench

Reproducible local benchmarks for coding, tool calling and interpretation of synthetic Home Assistant data. No connection to a real home, credentials or changes to Hermes/llama-swap. This is a sanitized public snapshot of a local benchmark repository.

## Included suites

- `custom`: 9 coding tasks (168 edge cases) and 10 structured agent scenarios. Specifications originate from the November 6, 2026 experiment; an ambiguous availability question was replaced with explicit device mapping. Current prompts and response fields are English-only.
- `humaneval`: 164 official OpenAI HumanEval tasks (MIT), with pinned commit and SHA256 in `data/humaneval/PROVENANCE.json`. `--limit 10 --selection-seed 42` selects a deterministic smoke subset, **not official HumanEval pass@1**. We request complete functions through chat rather than raw completions; the full suite also uses an adapted protocol.
- Aggregate historical report: `results/legacy-20261106/REPORT.md`. Raw requests, responses, tool transcripts and detailed grading JSON remain local and are not published. Historical conditions differ from the current harness. Legacy sources are stored as `.py.txt`, not recommended executors; their prompts have been adapted to English, so they are not exact historical reproductions.
- Fail-closed `bubblewrap` sandbox for generated code: separate PID/network/user namespaces, no home filesystem, read-only root/system libraries, 16 MiB tmpfs, and CPU/RAM/output/time/process limits. This is defense in depth, not a VM or protection guaranteed against kernel exploits.

For new `results/*/REPORT.md` publications, generate or check the statistical sections against the [report template](docs/REPORT_TEMPLATE.md). Supply one local JSONL per model from the same suite and include the full planned comparison family. The report includes pass@1 intervals, paired tests, qualified ranking arrows, and sample-size limitations.

```sh
python3 -m bench report-matrix A.jsonl B.jsonl C.jsonl --output REPORT.md
```

## Quick start

Requires Linux, Python 3.12+, git and bubblewrap with user namespaces enabled. The original suites use Python's standard library. HumanEval+ additionally requires NumPy in the sandbox's system Python (validated here with NumPy 1.26.4). Model-free validation:

```sh
python3 -m unittest discover -s tests -v
python3 -m bench.verify_references
python3 -m bench list --suite custom
```

Start a separate local OpenAI-compatible llama-server with `--host 127.0.0.1 --slots`, the correct model and its native chat template. The harness does not start services, download models or edit production configuration.

```sh
python3 -m bench run \
  --endpoint http://127.0.0.1:18081/v1 --model MODEL_ALIAS \
  --suite custom --limit 19 --selection-seed 42 \
  --profile profiles/native-default.json \
  --timeout 180 --budget 1800 --output results/MODEL-custom.jsonl
python3 -m bench run \
  --endpoint http://127.0.0.1:18081/v1 --model MODEL_ALIAS \
  --suite humaneval --limit 10 --selection-seed 42 \
  --profile profiles/native-default.json \
  --timeout 180 --budget 1200 --output results/MODEL-humaneval10.jsonl
python3 -m bench report results/MODEL-custom.jsonl
```

`--task ID` selects a specific task. `--repeat 3` preserves every attempt rather than selecting the best. Output files use exclusive creation; existing runs are not overwritten.

## Sampling seeds and repeats

`--selection-seed` controls the ordered subset selected by `--limit` and defaults to 42. `--sampling-seeds` takes a comma-separated list of distinct integers from 0 to 2^32−2. Negative seeds and 4294967295 are rejected because llama.cpp treats `-1`/`0xFFFFFFFF` as a random seed, which would make the attempt irreproducible. If the flag is omitted, the sampling seed comes from the profile or defaults to 42. `--repeat` defaults to 1 and runs each task and sampling-seed pair that many times. Repeats reuse the specified seeds, so use different sampling seeds to test answer variation.

Use `profiles/sampled-t07.json` with a compatible endpoint for a sampling run. It uses temperature 0.7, `top_p=0.95` to keep a nucleus of likely tokens, and `top_k=40` to cap the candidate pool. The sampler settings are explicit so the run does not depend on the server's defaults for those parameters. The profile sets no `chat_template_kwargs`. When comparing against a non-thinking control such as `twil-nonthinking-2048.json`, add the same `chat_template_kwargs` in a copy of the profile so that only the sampling changes. Use an existing temperature-0 profile, such as `profiles/standard-2048.json`, for the control.

```sh
python3 -B -m bench run \
  --endpoint http://127.0.0.1:18081/v1 --model MODEL_ALIAS \
  --suite bfcl --limit 20 --selection-seed 42 --sampling-seeds 1,2,3 \
  --profile profiles/sampled-t07.json --output results/MODEL-bfcl-sampled.jsonl \
  --dry-run
```

`--dry-run` lists the selected tasks, sampling seeds, repeat count, and total attempts without contacting the endpoint or writing output. The example plans 60 attempts. Omit `--dry-run` to run them. The JSONL manifest records `selection_seed` and `sampling_seeds`. Each result records `sampling_seed` and the zero-based `repeat`, and its request uses that sampling seed.

`--seed` is deprecated. It keeps its historical meaning: it controls task selection only, and the request seed comes from the profile or the default of 42. It cannot be combined with `--selection-seed` or `--sampling-seeds`.

## Tokens and task time

Each attempt records server `usage` and, when llama.cpp sends it, `timings`. Prompt, completion, reasoning, and total tokens come from `usage`. Completion tokens include reasoning tokens when the server total shows they were reported separately (`total_tokens == prompt_tokens + completion_tokens + reasoning_tokens`), as with some GPT-OSS responses. Wall time is the sum of every request the task made, measured around generation and not grading. Prefill and decode seconds are `prompt_ms` and `predicted_ms` divided by 1000. A missing `usage` object is null. `timings.prompt_n` is not copied into the token fields. `--estimate-tokens` stores a labeled `/tokenize` estimate under `token_estimate` and leaves the usage fields null.

`python3 -m bench report` and `scripts/summarize_expanded.py` add the same aggregates per suite. The expanded auditor also adds them per model, over every attempt rather than as a median of suite medians. Totals, medians, and per-solved ratios are null when any attempt is missing that measurement. Per-solved ratios divide the complete total by functional passes. Published runs that predate these fields stay null and render as `n/a`; the numbers below are an example of the shape, not a measured model.

| Model | Suite | Total tokens | Median tokens/task | Tokens/solved | Total time s | Median time s | Time/solved s | Prefill s | Decode s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| example | custom | 600 | 200 | 300 | 6 | 2 | 3 | 0.9 | 4.7 |
| old-run | custom | n/a | n/a | n/a | 1.5 | 1.5 | 1.5 | n/a | n/a |

```json
{
  "tokens": {
    "attempts": 3,
    "attempts_with_usage": 3,
    "attempts_missing_usage": 0,
    "attempts_with_reasoning": 3,
    "prompt_tokens_total": 170,
    "completion_tokens_total": 430,
    "reasoning_tokens_total": 30,
    "total_tokens": 600,
    "median_tokens_per_task": 200,
    "tokens_per_solved_task": 300.0
  },
  "time": {
    "attempts": 3,
    "attempts_with_wall": 3,
    "attempts_with_prefill": 3,
    "attempts_with_decode": 3,
    "total_wall_s": 6.0,
    "median_wall_s": 2.0,
    "time_per_solved_task_s": 3.0,
    "total_prefill_s": 0.9,
    "median_prefill_s": 0.3,
    "prefill_per_solved_task_s": 0.45,
    "total_decode_s": 4.7,
    "median_decode_s": 1.5,
    "decode_per_solved_task_s": 2.35
  }
}
```

Planning estimates: 19 custom tasks may take 3-15 minutes depending on model/reasoning, and HumanEval10 approximately 2-10 minutes. These are not guarantees. `--budget` and `--timeout` stop the client; after a timeout, verify the server stopped generation. A `time_budget` stop means the run exhausted its wall-time budget. If a request times out at or after the deadline and the budget shortened its timeout below `--timeout`, the trace keeps its `infra_error` result with `score.budget_interrupted: true`, followed by a stop with `interrupted` details. `bench report` counts the result as an attempted error; `bench compare` scores it and the remaining unrun attempts as FAIL. Other transport errors stop the run for inspection. The runner never switches models automatically. The idle check is not an exclusive lock: use a dedicated benchmark server and coordinate GPU use.

## Fair comparisons

Use the [statistical comparison protocol and sample-size tables](docs/STATISTICS.md) to plan new runs and decide when to claim a model difference.

Run `python3 -m bench compare A.jsonl B.jsonl [C.jsonl ...]` to compare matched
task outcomes from one suite using exact McNemar and Holm correction. The
command reports discordant counts, p-values, pass-rate differences, and task
coverage. Add `--json` for machine-readable output. See the
[pairing and multi-seed rules](docs/STATISTICS.md#compare-result-files).

Each result row includes `score.status`. The report counts each status and gives pass@1
with and without infrastructure errors and confirmed timeouts in the denominator, each with
its 95% Wilson score interval. Add `--format markdown` for a table
with cells such as `0.8000 [0.4902; 0.9433]` for a synthetic 8 of 10 passes. See the
[status definitions and report fields](docs/PUBLIC_BENCHMARKS.md#attempt-statuses).
The report also shows seed-averaged functional pass@1, a 95% task-bootstrap
interval with usable draw counts, and per-seed rates with between-seed model
noise (`seed_summary` in JSON). Unresolved seeds are shown as `unknown`, and
unavailable intervals include a reason. The independent auditor recomputes
these fields from raw traces. See the [statistical formulas](docs/STATISTICS.md#seed-averaged-pass1-in-bench-report).

Use `--require-full-manifest` to require complete provenance before the runner contacts the server. Existing commands still accept partial or absent `--runtime-manifest` files and warn on stderr. The runner records dataset hashes, request settings, and a sampling seed for each planned attempt. See the [run manifest guide](docs/RUN_MANIFEST.md) for the operator-side hash builder, required settings, and schema.

Record GGUF URL/revision/hash/quantization, runtime version, backend, context, GPU offload, KV types, sampling, max_tokens and reasoning mode. Copy only an allowlist of parameters, never entire private configuration. Local JSONL output contains exact requests/responses, profile, IDs, seed, timing, commit/dirty flag and harness source SHA256. `--runtime-manifest sanitized.json` embeds a separate manifest and its SHA256; runtime provenance is null without it. Keep an additional `runtime-manifest.json` beside each run. Audit results before any publication.

Do not force an always-thinking model into unsupported non-thinking mode. Profiles are explicit JSON files. LFM needs a larger max_tokens budget and native reasoning. `profiles/nonthinking.json` is only for models supporting enable_thinking; `reasoning-low.json` is for compatible endpoints. Native-default imposes no model-specific flags.

Coding correctness is separate from Markdown/JSON formatting. Agent functional scores check specified fields/calls, not complete explanation semantics, language quality or general safety. Small subsets have considerable uncertainty. Public tasks may occur in training data. Do not combine different seeds, subsets, quantizations or historical scores into a single ranking. English-adapted prompts have not inherited the historical model scores.

## Extending the suite

1. Add specifications, independent test cases and references to `bench/custom_coding.py`, or messages/tools and expectations to `custom_agents.py`/`agent_grading.py`.
2. Never add live sensor data or secrets. All fixtures must be synthetic and all repository text must be English.
3. Add grading unit tests; validate reference and known-wrong solutions.
4. Register new suites through `load_suite` with pinned datasets, licensing and provenance. Full SWE-bench needs large containers and long agent loops, so it is not enabled here.

## Validation

Model-free checks cover unit tests, sandbox home/network/timeout probes, 164 canonical HumanEval solutions, all HumanEval+ canonical solutions with the documented HumanEval/32 exception, and 9 custom references.

HumanEval+ gives reference generation and candidate grading separate sandbox budgets. The reference cache lives in the ignored `.cache/humanevalplus/` directory. Set `BENCH_HUMANEVALPLUS_CACHE_DIR` to override it. The v3 grading protocol invalidates old reference entries. An existing cache directory owned by the current user has group/other write bits removed with a warning when needed; directories owned by another user are rejected. Run `python3 -m bench warm-cache --suite humanevalplus --limit 164 --seed 42` before an overnight run: cold reference generation counts against `bench run --budget`. Warm-up uses the reference sandbox without contacting a model, and shares the cache location with `bench run`. `warm-cache` reports the affected task and cache path and exits nonzero if a generated reference cannot be written or read back as valid. It supports `--limit` and `--seed` for selection, but does not accept `run`’s `--task`, `--selection-seed`, or `--sampling-seeds`. Use its `--seed` to match the run's effective selection seed, or warm all 164 tasks to cover any subset; sampling seeds do not affect reference values. See the [cache format and historical replay procedure](docs/PUBLIC_BENCHMARKS.md#humaneval-reference-cache).

## Licenses

The original harness, documentation and synthetic fixtures in this repository are licensed under the Apache License 2.0; see [LICENSE](LICENSE). HumanEval uses MIT; its full unmodified upstream license accompanies the dataset. Third-party data in `data/bfcl` and `data/humanevalplus` keep their own upstream licenses; see the LICENSE and PROVENANCE files in those directories. Models have their own licenses and are not included in Git.

## Grading limitations

Comparisons are isolated from the candidate namespace; early exit does not imply success. The sandbox protects the host, but this Python harness is not cryptographically protected against deliberate grading attacks through introspection. Intentionally hostile code needs a separate VM and further hardening. This is not a guarantee of agent safety.

Candidate manifests in `manifests/` describe expected upstream hashes and pinned revisions, not completed downloads or measured results. Record local validation only after hashing the complete file. LFM always-thinking uses a separately recorded output budget (`profiles/lfm-native.json`); this is not an equal-compute comparison.

## Separate performance profile

`profiles/performance.json` and `python3 -m bench.performance` measure native llama.cpp prefill/decode, warm/cache phases and sampled memory. See [docs/PERFORMANCE.md](docs/PERFORMANCE.md) for the MTP/context/build matrix, cold/warm definitions and mandatory correctness checks. The runner does not change production services.

## Matched English model comparison

[November 7 comparison](results/comparison-20261107/REPORT.md) covers Qwen,
Devstral, GLM, Laguna and TwIL practical runs, plus a separate TwIL thinking track.
Only aggregate metrics are included; raw responses and logs remain local.

## Seven installed models

[Complete seven-model comparison](results/seven-models-20261107/REPORT.md) adds Qwen27, both Gemma sizes, MiMo9 and a separately labeled GPT-OSS native reasoning track.

## Full public and synthetic comparison

HumanEval+ (164 tasks, 124,253 cases), a frozen 100-case BFCL subset and 32-case assist-mini are available. See [protocols, validation caveats and run procedure](docs/PUBLIC_BENCHMARKS.md). These adapted protocols are reported separately from historical smoke results.

[Audited six-model public benchmark results](results/public-20261107/REPORT.md) include all 164 HumanEval+ tasks, the fixed BFCL sample and assist-mini v2. Qwen27 and Gemma12 are complete; the report records checkpoint recovery and comparisons with earlier smoke tests.

Before publishing a run, use the standalone trace auditor and manually review the seeded sample. See the [publication audit procedure](docs/PUBLICATION.md#audit-a-run-before-publication).

## Inkling 2 Mini on UM790 Pro

[Inkling 2 Mini vs local Qwen MTP](results/inkling2-mini-um790-20261121/REPORT.md) adds a paired Vulkan comparison, a short same-runtime control and separately labeled quality extension.
