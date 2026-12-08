# Public snapshot provenance

Source local commit: 091b081e39dbf0565b2780c338ef04308ce813af.

This publication is a sanitized snapshot, not the original local Git history. Local account paths and the machine hostname were replaced with generic placeholders. No model weights, credentials, real Home Assistant records or unfinished performance results are included. Benchmark fixtures and example prompts are synthetic. Historical raw requests, responses, tool-call transcripts and detailed grading JSON are intentionally excluded from this public snapshot. Only the aggregate report is included. Deliberately malicious instructions in test fixtures are data, never instructions.

HumanEval is redistributed under its upstream MIT license; see data/humaneval/LICENSE and PROVENANCE.json. The original harness is licensed under the Apache License 2.0; see [LICENSE](../LICENSE).

New candidate model manifests are pending plans, not evidence of successful downloads or inference.

## Audit a run before publication

**Any discrepancy blocks publication.** Resolve every aggregate, coverage,
or manual verdict discrepancy before publishing.

1. Select the local JSONL files for the run. Include every resumed part and
   exclude smoke or abandoned runs. For the November 7 expanded comparison,
   use the retained traces in the same layout as the summary exporter:

   ```sh
   python3 -B scripts/audit_independent.py \
     --input-root LOCAL_TRACE_ROOT --trace-glob '*/full-*.jsonl' \
     --summary results/public-20261107/SUMMARY.json --sample 20 --sample-seed 42
   ```

2. Check the exit status and resolve any printed differences. The auditor
   recomputes attempted, functional, strict, truncated, and transport or runner
   error counts for every model and suite. It compares BFCL and assist-mini
   categories and other score and timing metrics present in the summary. If
   the summary includes per-file provenance, it compares the trace SHA-256
   hashes and attempt counts. Check the counts and rounded timings in
   `REPORT.md` against the audited JSON.
3. Open `results/<run>/AUDIT.md`. For each sampled attempt, open the full
   request, response, and verdict at the indicated JSONL line. Check the
   request against the intended task, then judge the response against the
   suite rubric. Confirm the functional and strict verdicts, including the
   handling of truncation or errors. Check the box only if the verdict agrees.
   Record discrepancies and the reviewer's name and date in the file.
4. Keep `AUDIT.md` with the local review records. Git ignores this file under
   `results/<run>/` because it contains raw excerpts. Generating a new sample
   replaces the previous file and its review notes.

The auditor reads manifests for expected task IDs, repeats, and seeds. It
checks complete coverage and unique attempts within each model and suite,
including across resumed files. It also checks that strict passes are
functional passes and that length-truncated responses fail. The default glob
is `**/*.jsonl`. For a single model and suite, you can also pass the JSON
output of `python3 -B -m bench report` as `--summary`.

The command prints total recorded attempt seconds (`wall_s`), token usage,
and llama.cpp `prompt_ms` and `predicted_ms` per model and suite. It sums the
records that have each field and compares sums published in the summary.

Sampling is without replacement across all models within each suite. It
selects every available attempt when a suite is smaller than the requested
sample. The same traces and sampling seed reproduce the selection.
Omitting `--sample` runs the automated audit alone. The script checks the
aggregates and recorded verdicts. Humans verify the sampled verdicts against
the rubric. Independent grading is tracked in [WOR-52](https://linear.app/pet-work/issue/WOR-52).

The published November 7 snapshot contains 1,776 attempts in its aggregate.
The raw traces required to verify those counts remain local.

## English-only revision

All current documentation, prompts and response fields are English. The language-specific summary trial was removed rather than relabeled as an English measurement. Historical aggregate results remain historical; they are not scores for the translated prompts. Legacy source prompts are English adaptations, not byte-for-byte historical artifacts. Public Git history is retained; this change does not erase earlier versions. Third-party dataset and license bytes are unchanged.
