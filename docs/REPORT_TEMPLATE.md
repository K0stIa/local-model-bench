# Publication report template

Run `python3 -m bench report-matrix A.jsonl B.jsonl … --output REPORT.md`
for each suite. Supply the full planned roster. Use `--family-size N` to check
the unordered pair count implied by the supplied file count. This is a sanity
check, not roster enforcement: it cannot detect a model missing from both the
plan and the supplied files. Omitting it emits an implicit-family note on stderr.
Use `--primary-seed N` to record a predesignated claim seed and `--format json`
for machine checks.

Keep this section order in each published `results/*/REPORT.md`:

1. **Scope:** benchmark-sample and locally adapted protocol disclaimer,
   suite, claim seed, and Holm family size and source.
2. **Pass@1:** model IDs, denominators, point estimates, and labeled 95%
   Wilson or task-cluster bootstrap intervals. For a single seed with repeats,
   the column shows a majority-vote task pass rate that can differ from
   `bench report`'s pooled pass@1 across attempts. Run files use unique basename
   labels.
3. **Pairwise significance matrix:** all planned pairs, discordant counts,
   signed gaps, exact and adjusted p-values, seed-interval status, verdicts,
   and incompleteness warnings. Separate sensitivity analyses from claims.
4. **Ranking:** established pairwise arrows (with dropped-task warnings when
   incomplete), explicitly labeled tie groups, and a standing for every model.
5. **Sample-size limitations:** retained paired task counts, MDE planning
   scenarios, and observed discordance and MDE for each pair.

Apply the [ranking rules](STATISTICS.md#report-matrix-and-ranking-rules) to
any narrative around the generated tables. Preserve earlier publications as
historical snapshots. Aggregate-only data cannot establish paired claims.
