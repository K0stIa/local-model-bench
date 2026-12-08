# Public snapshot provenance

Source local commit: 091b081e39dbf0565b2780c338ef04308ce813af.

This publication is a sanitized snapshot, not the original local Git history. Local account paths and the machine hostname were replaced with generic placeholders. No model weights, credentials, real Home Assistant records or unfinished performance results are included. Benchmark fixtures and example prompts are synthetic. Historical raw requests, responses, tool-call transcripts and detailed grading JSON are intentionally excluded from this public snapshot. Only the aggregate report is included. Deliberately malicious instructions in test fixtures are data, never instructions.

HumanEval is redistributed under its upstream MIT license; see data/humaneval/LICENSE and PROVENANCE.json. The original harness is licensed under the Apache License 2.0; see [LICENSE](../LICENSE).

New candidate model manifests are pending plans, not evidence of successful downloads or inference.

## Audit a run before publication

**Any discrepancy blocks publication.** Resolve every aggregate, coverage,
or manual verdict discrepancy before publishing.

Acceptance for `public-20261107` is pending until the local raw traces are
available for audit and review.

1. Select the local JSONL files for the run. Include every resumed part and
   exclude smoke or abandoned runs. For the November 7 expanded comparison,
   use the retained traces in the same layout as the summary exporter:

   ```sh
   python3 -B scripts/audit_independent.py \
     --input-root LOCAL_TRACE_ROOT --trace-glob '*/full-*.jsonl' \
     --expected-counts humanevalplus=164,bfcl=100,assist-mini=32 \
     --summary results/public-20261107/SUMMARY.json --sample 20 --sample-seed 42
   ```

2. Check the exit status and resolve any printed differences. The auditor
   recomputes attempted, functional, strict, truncated, and transport or runner
   error counts for every model and suite. It compares BFCL and assist-mini
   categories and other score and timing metrics present in the summary. If
   the summary includes per-file provenance, it compares the trace SHA-256
   hashes and attempt counts. Manually compare the counts and rounded timings
   in `REPORT.md` against the audited JSON.
3. Open `results/<run>/AUDIT.md`. For each sampled attempt, open the full
   request, response, and verdict at the indicated JSONL line. Check the
   request against the intended task, then judge the response against the
   suite rubric. Confirm the functional and strict verdicts, including the
   handling of truncation or errors. Check the box only if the verdict agrees.
   Record discrepancies in `AUDIT.md`.
4. Keep `AUDIT.md` local. Git ignores it under `results/<run>/` because it
   contains raw excerpts. Use `--force` to replace an existing sample and its
   review notes. The reviewer records sign-off in the publication notes with
   their name, review date, and counts of matching and discrepant verdicts.

The auditor checks complete coverage and unique attempts against the original
manifest for each model and suite. Each resumed manifest must use the same
seed and profile and list only tasks from the original manifest. Use
`--expected-tasks FILE` with a JSON mapping of suite names to task ID lists
or `--expected-counts suite=N,...` with distinct task counts to check coverage
against independent expectations. Each model must have exactly the suites
listed by those options. The auditor also checks that strict passes are
functional passes, responses with `finish_reason=length` fail, and
`score.status == "pass"` agrees with the functional verdict. The default glob
is `**/*.jsonl`. For a single model and suite, you can also pass the JSON
output of `python3 -B -m bench report` as `--summary`.

The auditor uses recorded `score.status` values and derives missing statuses
from the verdict, finish reason, and execution evidence. It checks status
counts, both pass@1 rates, and the denominator that excludes infrastructure
errors and CPU and wall timeouts. It checks `length_finishes` separately from
the `truncated` status count. Legacy summaries use `truncated` for the raw
length count.

The command prints sums of recorded `wall_s` and available token, prefill,
and decode measurements per model and suite. It uses the recorded task
accounts for token, prefill, and decode measurements and falls back to
response data for legacy traces. For nested `tokens` and `time` metrics,
totals and medians are `null` when any attempt lacks the measurement.
Response medians exclude error rows.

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
