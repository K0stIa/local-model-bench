# Publication report template

Run `python3 -m bench report-matrix A.jsonl B.jsonl … --output REPORT.md`
for each suite. Supply the full planned roster. Use `--primary-seed N` to
record a predesignated claim seed, and `--format json` for machine checks.

Keep this section order in each published `results/*/REPORT.md`:

1. **Scope:** benchmark-sample and locally adapted protocol disclaimer,
   suite, claim seed, and Holm family size.
2. **Pass@1:** model IDs, denominators, point estimates, and labeled 95%
   Wilson or task-cluster bootstrap intervals.
3. **Pairwise significance matrix:** all planned pairs, discordant counts,
   signed gaps, exact and adjusted p-values, seed-interval status, verdicts,
   and incompleteness warnings. Separate sensitivity analyses from claims.
4. **Ranking:** established pairwise arrows and explicitly labeled ties.
5. **Sample-size limitations:** retained paired task counts, MDE planning
   scenarios, and observed discordance and MDE for each pair.

Apply the [ranking rules](STATISTICS.md#report-matrix-and-ranking-rules) to
any narrative around the generated tables. Preserve earlier publications as
historical snapshots. Aggregate-only data cannot establish paired claims.
