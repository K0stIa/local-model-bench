# Publication report template

Run `python3 -m bench report-matrix A.jsonl B.jsonl … --output REPORT.md`
for each suite. Supply the full planned roster. Use `--family-size N` to check
the unordered pair count implied by the supplied file count. A missing planned
model shrinks the Holm family and can make adjusted p-values anti-conservative.
Always supply every planned model. For a model with no usable run, provide its
JSONL with the manifest and no retained attempts so its pairs are marked
**not evaluable** and contribute p = 1, preserving the planned family size. Omitting
`--family-size` emits an implicit-family note on stderr.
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
3. **Pairwise significance matrix:** all planned pairs, discordant counts,
   signed gaps, exact and adjusted p-values, seed-interval status, verdicts,
   and incompleteness warnings. Separate sensitivity analyses from claims.
4. **Ranking:** established pairwise arrows (with dropped-task warnings when
   incomplete), explicitly labeled full or partial ties, and a standing for every model.
5. **Sample-size limitations:** retained paired task counts, MDE planning
   scenarios, and observed discordance and MDE for each pair.

Apply the [ranking rules](STATISTICS.md#report-matrix-and-ranking-rules) to
any narrative around the generated tables. Preserve earlier publications as
historical snapshots. Aggregate-only data cannot establish paired claims.
