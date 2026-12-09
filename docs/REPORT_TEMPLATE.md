# Publication report template

Run `python3 -m bench report-matrix A.jsonl B.jsonl … --output REPORT.md`
for each suite. Supply the full planned roster. Use `--family-size N` to check
the unordered pair count implied by the supplied file count. A missing planned
model shrinks the Holm family and can make adjusted p-values anti-conservative.
Always supply every planned model. For an unrun model, use a manifest-only
JSONL with `"sampling_seeds": []` and no planned attempts, or a JSONL with an
`{"type": "stop", "reason": "error_requires_inspection"}` row so missing
planned attempts are excluded from scoring. These forms mark the model's pairs
**not evaluable** and contribute p = 1, preserving the family size. Never use a
manifest with `task_ids` and sampling seeds but no results or inspection stop
for an unrun model: every planned attempt scores FAIL (pass@1 = 0), and other
models can receive real arrows over the unrun model. Omitting `--family-size`
emits an implicit-family note on stderr.
Use `--primary-seed N` to record a predesignated claim seed and `--format json`
for machine checks.

Keep this section order in each published `results/*/REPORT.md`:

1. **Scope:** benchmark-sample and locally adapted protocol disclaimer,
   suite, claim seed, and Holm family size and source.
2. **Pass@1:** model IDs, denominators, point estimates, and labeled 95%
   Wilson or task-cluster bootstrap intervals. Pass@1 averages per-task pass
   fractions within each seed and weights seeds equally. On a single seed,
   unequal retained attempt counts can make it differ from `bench report`'s
   pooled pass@1. Run files use unique basename labels.
   Path-like model names drop any leading Windows drive prefix or UNC share root, use the
   last nonempty component split on `/` or `\`, and fall back to the run-file
   label for an empty component, `.` or `..`. Numbered suffixes distinguish
   different originals while preserving plain names, regardless of input order.
   A name with a literal backslash (e.g. `mod\el`) is shortened to the part
   after the last backslash.
3. **Pairwise significance matrix:** all planned pairs, discordant counts,
   signed gaps, exact and adjusted p-values, seed-interval status, verdicts,
   and incompleteness warnings. Separate sensitivity analyses from claims.
4. **Ranking:** established pairwise arrows (with dropped-task warnings when
   incomplete), explicitly labeled full or partial ties, and a standing for every model.
5. **Sample-size limitations:** retained paired task counts, MDE planning
   scenarios, and observed discordance and 80%-power MDE at both 0.05 and
   the Holm bound 0.05 / family size for each pair.

Apply the [ranking rules](STATISTICS.md#report-matrix-and-ranking-rules) to
any narrative around the generated tables. Preserve earlier publications as
historical snapshots. Aggregate-only data cannot establish paired claims.
