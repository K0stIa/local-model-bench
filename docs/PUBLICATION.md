# Public snapshot provenance

Source local commit: 091b081e39dbf0565b2780c338ef04308ce813af.

This publication is a sanitized snapshot, not the original local Git history. Local account paths and the machine hostname were replaced with generic placeholders. No model weights, credentials, real Home Assistant records or unfinished performance results are included. Benchmark fixtures and example prompts are synthetic. Historical raw requests, responses, tool-call transcripts and detailed grading JSON are intentionally excluded from this public snapshot. Only the aggregate report is included. Deliberately malicious instructions in test fixtures are data, never instructions.

HumanEval is redistributed under its upstream MIT license; see data/humaneval/LICENSE and PROVENANCE.json. The original harness is licensed under the Apache License 2.0; see [LICENSE](../LICENSE).

New candidate model manifests are pending plans, not evidence of successful downloads or inference.

## Statistical report template

Produce each new `results/*/REPORT.md` with `bench report-matrix`, or check
its statistical sections against the generated output for each suite. Follow
[the report template](REPORT_TEMPLATE.md) and retain the raw JSONL locally
for independent recomputation. Historical aggregate-only reports cannot
supply paired evidence for new superiority claims.

## Audit a run before publication

For the paired claims, run `python3 -m scripts.audit_independent --matrix A.jsonl B.jsonl --report-json matrix.json` with the raw files in the same order used to generate the report. Pass the same `--primary-seed` if the report used an override. The audit writes recomputed JSON to stdout and reports every discrepancy in the audited fields on stderr (exit 1), or `no discrepancies` (exit 0). MDE is outside this audit.

**Any discrepancy blocks publication.** Resolve every aggregate, coverage,
or manual verdict discrepancy before publishing.

Acceptance for `public-20261107` is pending until the local raw traces are
available for audit and review.

1. Select the local JSONL files for the run. Include every resumed part and
   exclude smoke or abandoned runs. For the November 7 expanded comparison,
   use the retained traces in the same layout as the summary exporter.

   ```sh
   python3 -B scripts/audit_independent.py \
     --input-root LOCAL_TRACE_ROOT --trace-glob '*/full-*.jsonl' \
     --expected-tasks results/public-20261107/EXPECTED_TASKS.json \
     --expected-models qwen35,gemma26,laguna,gptoss20,qwen27,gemma12 \
     --summary results/public-20261107/SUMMARY.json --sample 20 --sample-seed 42
   ```

2. Check the exit status and resolve any differences. Exit code 1 means the
   aggregate audit failed. Exit code 3 means the aggregates matched and a
   review file could not be written. The auditor checks the published
   aggregates, completed models, and attempt counts against the traces.
   For each provenance entry, it checks the trace hash and attempt count, plus
   the Git commit, source hash, protocol, request timeout, profile, and published
   runtime values against its manifest. A model's `bfcl_protocol` must equal
   the single protocol in its BFCL manifests. Unverified numeric fields fail the audit.
   Other unverified fields appear as warnings. The auditor allows the top-level
   `protocol`, `raw_traces_published`, and `pending_models` metadata.
   The auditor does not parse `REPORT.md`. Manually compare its counts and
   Wilson bounds, and rounded timings with the audited JSON.
3. Open `results/<run>/AUDIT.md` locally. It lists the input directory and the
   SHA-256 hash of each trace file. Each sample contains a request, an excerpt
   of the assistant's content and tool calls when available, and the recorded
   verdict. Use the indicated JSONL line to read the full record. Check the
   request against the intended task and judge the response against the suite
   rubric. Confirm the functional and strict verdicts, including truncation and
   errors. Check the box only if the verdict agrees. Record discrepancies in
   `AUDIT.md`.
4. Keep `AUDIT.md` local. Git ignores it under `results/<run>/` because it
   contains raw excerpts. Fill in `reviewer`, `date`, `matched`, and
   `discrepant` in `results/<run>/AUDIT-SIGNOFF.json` after reviewing the
   sample, and set each sampled attempt's `review` to `"match"` or
   `"discrepant"`. Commit the completed sign-off with the publication. The
   sign-off records the auditor script and trace SHA-256 hashes, the SHA-256 of
   the audited summary and of the `--expected-tasks` file, the expected counts
   and models, the sample seed, the requested number of attempts per suite, the
   sampled attempt keys, and the aggregate audit result. Expected-coverage
   fields are `null` when that option was not used. Raw excerpts and local paths stay in `AUDIT.md`.
   Use `--force` to replace both review files and reset their review notes and
   sign-off fields.

The auditor checks complete coverage and unique attempts against the original
manifest for each model and suite. Each resumed manifest must use the same
selection seed and profile and draw its tasks and sampling seeds from the
original manifest. Each result, including a transport error, must record an
integer `request.seed` that matches the row's `sampling_seed` and belongs to
the manifest's attempt plan. A row can omit `sampling_seed` only when the
manifest has a single sampling seed. The auditor uses that seed. For legacy
manifests without `sampling_seeds`, the auditor takes the seed from
`profile.seed` or falls back to 42, the seed the legacy client sent when the
profile had none. The manifest's `seed` only selects tasks. A missing
`request.seed` fails the audit for all traces.

The November 7 task ID list uses selection seed 42 for
164 HumanEval+, 100 BFCL, and 32 assist-mini tasks from `bench.core.select_tasks`. Use
`--expected-tasks FILE` with a JSON mapping of suite names to task ID lists
or `--expected-counts suite=N,...` with distinct task counts to check coverage
against independent expectations. Each model must have exactly the suites
listed by those options. Use `--expected-models a,b,...` to require exactly
those model directories. Without these options, the auditor prints a warning:
it checks coverage only against the traces' own manifests, so a task or
model removed from both the traces and the summary goes unnoticed. Always pass
them before publishing. The auditor also checks that strict passes are
functional passes, responses with `finish_reason=length` fail, and
`score.status == "pass"` agrees with the functional verdict. The default glob
is `**/*.jsonl`. For a single model and suite, you can also pass the JSON
output of `python3 -B -m bench report` as `--summary`. That mode needs a
trace glob that matches exactly one model and suite, so a resumed run split
across several files must be audited with an expanded summary instead.

The auditor uses recorded `score.status` values and derives missing statuses
from the verdict, finish reason, and execution evidence. It checks status
counts, both pass@1 rates, and the denominator that excludes infrastructure
errors and CPU and wall timeouts. It recomputes any published Wilson bounds
from the raw counts, including suite and category bounds. It checks
`length_finishes` separately from the `truncated` status count. Legacy
summaries use `truncated` for the raw length count.

The auditor's status rules deliberately match `bench.status`. A tested parity
check keeps them in sync, so a classification bug in bench would be
reproduced, not caught. Independent verdict checking is out of scope here; it
is the manual sample below and WOR-52.

The command prints sums of recorded `wall_s` and totals for token, prefill,
and decode measurements per model and suite. It uses the recorded task
accounts for token, prefill, and decode measurements and falls back to
response data for legacy traces. Flat token, prefill, and decode sums and
nested token and time totals and medians are `null` when any attempt lacks
the measurement. Response medians exclude error rows and are `null` when any
other response lacks the value, because the exporter takes them over every
response. Published timing totals, medians, and times per solved task must
equal the recomputed value rounded as `bench.metrics` rounds it: 4 decimal
places for wall time and times per solved task, 6 for prefill and decode. A
published value with fewer digits, such as 1234.6 for 1234.5678, fails.
Response medians in expanded summaries are not rounded and must match to
floating-point precision.

Sampling is without replacement across all models within each suite. It
selects every available attempt when a suite is smaller than the requested
sample. The same traces and sampling seed reproduce the selection for a suite
when other suites are added or removed.
Omitting `--sample` runs the automated audit alone. The script checks the
aggregates and recorded verdicts. Humans verify the sampled verdicts against
the rubric. Independent grading is tracked in [WOR-52](https://linear.app/pet-work/issue/WOR-52).

The November 7 snapshot reports 1,776 attempts.

## English-only revision

All current documentation, prompts and response fields are English. The language-specific summary trial was removed rather than relabeled as an English measurement. Historical aggregate results remain historical; they are not scores for the translated prompts. Legacy source prompts are English adaptations, not byte-for-byte historical artifacts. Public Git history is retained; this change does not erase earlier versions. Third-party dataset and license bytes are unchanged.
