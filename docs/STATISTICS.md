# Statistical comparison protocol

This is the adopted default for new benchmark data. Kostia can change the
default before data collection. Record the suite, task IDs, model roster,
scoring rule, matched seeds, primary seed, and any retry policy before the run.

## Wilson score intervals for reported proportions

The 95% Wilson score interval estimates a proportion over tasks. With `k`
passes in `n` tasks, let `p̂ = k/n` and `z = Φ⁻¹(0.975)`. The interval inverts
the binomial score test. Its bounds solve
`(p̂ − p)² = z² p(1 − p)/n`.

- Center `(p̂ + z²/(2n)) / (1 + z²/n)`
- Half-width `z × sqrt(p̂(1 − p̂)/n + z²/(4n²)) / (1 + z²/n)`

Subtract and add the half-width to the center, with endpoints bounded by
`[0, 1]`. The lower bound is exactly 0 with zero passes. The upper bound is
exactly 1 when every task passes. With no tasks, the interval is undefined and
`bench.stats.wilson_interval(0, 0)` returns `None`.

Wilson has better coverage than the Wald interval for small samples and rates
near 0 or 1. The Wald interval can extend beyond `[0, 1]` and collapses to a
point when every task has the same outcome. See [Brown, Cai & DasGupta (2001),
“Interval Estimation for a Binomial Proportion”](https://doi.org/10.1214/ss/1009213286).

Each interval is for one model and suite or category, without a
multiple-comparison correction. Each BFCL category uses its own cases.
`bench report` uses the recorded attempt counts for each denominator, so
pooling repeats or seeds counts every recorded attempt. The Wilson interval
describes the observed pass proportion.

## Seed-averaged pass@1 in `bench report`

For task `t` and sampling seed `s`, let `x_ts` be the mean of `functional_pass`
across retained attempts for that pair. Retain recorded attempts using the
report's with-exclusions rules (drop infrastructure errors and confirmed CPU
and wall timeouts). Pairs with no retained attempts are missing. For seed `s`,
compute `p_s = sum_t x_ts / n_s` over its `n_s` retained tasks. The model's
pass@1 is `mean = sum_s p_s / S`, equally weighting the `S` evaluable seeds.
The JSON `seed_summary` includes `n_tasks` (the union of retained task IDs),
`n_seeds`, and `per_seed` rates and task denominators. A result with no
resolvable seed is included in one explicit unknown group (`null` in JSON),
sorted after numeric seeds. Seed resolution uses the result, request, or a
unique matching manifest attempt or manifest seed; a legacy manifest without
seed metadata keeps its historical default of 42. Invalid planned-attempt
entries are ignored for seed inference in `bench report`.

For the 95% CI, use `random.Random(0).choices` to draw `n_tasks` task IDs
with replacement from the sorted union, 2,000 times by default. For each draw,
average the precomputed `x_ts` values for each seed over its covered sampled
tasks, counting a task once per occurrence. Average the resulting seed means,
omitting only seeds with no coverage in that draw. A draw with no covered seed
is unusable; every draw from a nonempty union has coverage. With complete
coverage, average the seed rates within each task first, then average those
cluster means over the draw, preserving the original floating-point order.
Take the inclusive 2.5th and 97.5th percentiles (linear interpolation at
`(B - 1) * p` in the sorted usable estimates, with `B` usable draws).

JSON records `bootstrap_draws_requested`, `bootstrap_draws_used`, and
`bootstrap_ci_unavailable_reason`. The CI is unavailable with fewer than half
(rounding down) of requested draws or fewer than two usable draws. Markdown
shows the reason as `CI unavailable`. The independent auditor recomputes the
CLI's default estimator and checks the exact endpoints and draw counts.
Tasks are the unit that generalises. Outcomes on the same task across seeds
can be positively correlated, so independently resampling attempts can yield
an interval that is too narrow. This CI is conditional on the observed seeds.

Report between-seed sample SD `sqrt(sum_s (p_s − mean)^2 / (S − 1))` and range
`[min(p_s), max(p_s)]` separately as model noise. This spread describes the
observed seed rates and can also reflect differing task coverage; it is not a
CI for generalisation. Few seeds give a noisy estimate of spread. With one
seed the task bootstrap still applies and spread is undefined. With no
retained tasks the mean, interval, and spread are undefined. JSON uses `null`
for undefined values; Markdown uses `n/a` for the mean and spread, and
`CI unavailable` for the interval.

`bench.stats.pass_at_k` optionally estimates pass@k from per-task counts. For
`n` attempts and `c` passes, the unbiased estimator under independent draws
from the same sampling distribution is `1 − C(n−c,k) / C(n,k)`
([Chen et al., 2021](https://arxiv.org/abs/2107.03374)). The implementation
uses `1 − product_(i=0)^(k−1) (1 − c/(n−i))` (or 1 if `n−c < k`) and
averages across tasks. It returns `None` if any task has fewer than `k`
attempts or there are no tasks. The helper is separate from the CLI report.

The task-bootstrap interval is descriptive and leaves the pairwise claim
protocol below unchanged.

## When to claim a difference

Apply the following claim conditions to each model pair and suite.

1. The exact two-sided McNemar test has Holm-adjusted p < 0.05. On the
   designated primary seed, pair one functional pass/fail outcome per model
   by task ID. With `b` tasks passed by A alone and `c` passed by B alone,
   the raw p-value is `min(1, 2 × P[Binomial(b+c, 0.5) ≤ min(b,c)])`.
   The p-value is 1 when there are no discordant pairs. Apply Holm's
   step-down correction to all unordered model pairs in that suite and
   comparison, which gives 15 pairs for six models. For the sorted p-values
   `p_(1), …, p_(m)`, the adjusted value at rank `i` is the running maximum
   of `(m − j + 1) × p_(j)` through rank `i`, capped at 1. Use a p-value of
   1 for an unevaluable pair to retain the planned family size.
2. The models have non-overlapping pass@1 intervals based on at least three
   seeds shared by both models. Include the primary seed. For each model,
   divide the number of passed tasks by the number of retained tasks on each
   seed. A task passes by strict majority of its retained repeats on that seed,
   the same rule `bench compare` uses for McNemar. With one attempt per task,
   this is functional passes divided by retained tasks. Use the same task IDs for every
   seed and both models in the pair. Form a two-sided 95% Student t interval
   as `mean ± t_(0.975, k−1) × s / sqrt(k)`, where `k` is the seed count and
   `s` is the sample standard deviation of the `k` fractions. Endpoints
   that touch count as overlap. If either model has `s = 0`, the interval
   condition is uninformative. Report **seed variance not observed** and base
   the verdict on the Holm-adjusted McNemar test alone.

If any applicable condition fails, report **difference not established**.
The primary seed gives one paired observation per task for McNemar. The t
interval uses variability between seed means on the fixed task set. Its
critical value accounts for estimating the variance from few independent
seeds, assuming the seed means are approximately normal. Three seeds give a
limited estimate of that variance.

## Scoring timeouts and infrastructure failures

WOR-292 introduces the outcome statuses used for scoring.

- Score `pass` as PASS. Score `wrong_answer`, `runtime_error`, and
  `format_error` as FAIL.
- Score model-caused limits as FAIL. Use `timeout_cpu`, `timeout_wall`, or
  `oom` when the candidate exceeds its CPU, wall-time, or memory limit during
  execution. Use `truncated` when generation hits `max_tokens`.
- Use `infra_error` for harness or infrastructure failures such as transport
  errors, a server crash, or sandbox setup failure. Apply the recorded retry
  policy with the same task, seed, and configuration. Keep the original
  outcomes in the audit record. In the primary analysis, exclude only
  infrastructure failures that remain after retries.

The harness's `pass_at_1_with_exclusions` aggregate also drops timeouts. It is
a descriptive rate, not the primary claim analysis. The claim analysis uses
the per-task statuses as scored in this section.

For legacy JSONL records without a status, map a record with `error` to
`infra_error`. Otherwise, `score.functional_pass` of `true` maps to PASS and
`false` maps to FAIL.

If the cause remains ambiguous after the recorded retry policy, count the
outcome as FAIL in the primary analysis. Examples include the `unknown` status
(such as a `SIGKILL` recorded as `ambiguous_sigkill`), a timeout of unknown
origin, and a missing result with no recorded cause. As a sensitivity analysis,
recompute and report the claim with ambiguous outcomes excluded as well.

In each analysis, if an outcome is excluded for either model on any planned
seed, drop that task from the paired test and both models' seed intervals.
Report the counts by status, including ambiguous and missing outcomes, by
model and seed. Report the retained task count for each pair. If more than 5%
of the suite's planned tasks are dropped for a pair, flag it as
**underpowered / incomplete** alongside the verdict. If no tasks remain,
report the pair as unevaluable.

## Minimum detectable effect and sample size

The minimum detectable effect (MDE) is the smallest absolute pass@1 gap with
80% power for one exact two-sided McNemar test at α = 0.05. The planning
assumptions are independent matched tasks and discordance fractions of 10%,
20%, and 30%. Use these fractions as planning scenarios.
Here `n` counts complete pairs of tasks or benchmark cases on one seed.
Holm correction and seed-interval separation can reduce the probability of a
claim below the power in the table.

MDE in percentage points (pp) by assumed discordant-pair fraction. The table
assumes no dropped tasks and rounds up to 0.01 pp. `unreachable` means that
even a gap equal to the discordance fraction falls short of 80% power. The
expansion targets are at least 500 BFCL cases and 150 to 200 assist-mini cases.

| Suite | n | 10% | 20% | 30% |
| --- | ---: | ---: | ---: | ---: |
| HumanEval+ | 164 | 7.04 | 10.12 | 12.28 |
| BFCL | 100 | 8.85 | 12.78 | 15.86 |
| BFCL | 500 | 4.07 | 5.75 | 7.02 |
| assist-mini | 32 | unreachable | unreachable | 26.67 |
| assist-mini | 150 | 7.35 | 10.59 | 12.85 |
| assist-mini | 200 | 6.41 | 9.12 | 11.13 |

The minimum sample sizes are the first `n` to reach 80% power for the given gap.
Power is not monotone in `n` because the exact rejection cutoffs are discrete.
Power can dip below 80% at `n+1`.

| Discordance | n for 5 pp | n for 10 pp |
| --- | ---: | ---: |
| 10% | 337 | 78 |
| 20% | 658 | 168 |
| 30% | 975 | 249 |

In the paired-proportion design, let `q` be the discordance fraction and `δ`
the absolute gap as a fraction. The two directions of discordance have
probabilities `(q + δ)/2` and `(q − δ)/2`, so `0 ≤ δ ≤ q`. The number of
discordances is `D ~ Binomial(n, q)`. Given `D=d`, the number in the favored
direction is `B ~ Binomial(d, (q + δ)/(2q))` for `q > 0`. For each `d`, sum
the probability of the two tails where the exact null p-value is below 0.05.
Weight that conditional power by `P(D=d)` and sum over `d`. When `q=0`, power
is zero. See R. J. Connor (1987), “Sample Size for Testing Differences in
Proportions for the Paired-Sample Design,” *Biometrics* 43(1), 207–211.

Published aggregate results alone lack the paired observations and repeated
seeds needed to apply the claim rule.

## Report matrix and ranking rules

`bench report-matrix` uses one JSONL per model from a single suite. It applies
Holm to all supplied pairs on the selected claim seed, using p = 1 for pairs
without retained tasks. Secondary seeds, pooled analyses, and a primary-seed
retest excluding ambiguous outcomes are sensitivity rows only. Use
`--primary-seed` to select the predesignated seed; the default matches
`bench compare`. Use `--family-size N` to check the planned unordered pair
count (mismatch exits with status 2). This checks only the number of supplied
files. A missing planned model shrinks the Holm family and can make adjusted
p-values anti-conservative. Always supply every planned model. For an unrun
model, use a manifest-only JSONL with `"sampling_seeds": []` and no planned
attempts, or a JSONL with an `{"type": "stop", "reason": "error_requires_inspection"}`
row so missing planned attempts are excluded from scoring. These forms mark its
pairs **not evaluable** and contribute p = 1, retaining the planned family size.
Never use a manifest with `task_ids` and sampling seeds but no results or
inspection stop for an unrun model: every planned attempt scores FAIL
(pass@1 = 0), and other models can receive real arrows over the unrun model.
When `--family-size` is omitted, the command notes the implicit size on stderr.
Run files use basenames with numbered suffixes to distinguish duplicates.
Path-like model names drop any leading Windows drive prefix or UNC share root, use the last
nonempty component split on `/` or `\`, and fall back to the run-file label for
an empty component, `.` or `..`. Numbered suffixes distinguish different originals
while preserving plain names, regardless of input order. A name with a literal
backslash (e.g. `mod\el`) is shortened to the part after the last backslash.
Markdown and JSON record the size and its source
(`family_size` and `family_size_source` in JSON). JSON identifies pair members
as `model_a` and `model_b`; `b` and `c` are discordant counts.

An arrow identifies a pair with Holm-adjusted McNemar p < 0.05 and separated
seed t intervals that agree with the claim-seed direction when applicable.
Endpoints that touch overlap. A direction conflict is shown as a not-established
verdict with `seed_interval_direction_conflict` in JSON. With fewer
than three retained shared seeds or zero observed seed variance, the arrow
depends on McNemar alone. Both the seed t intervals and the claim-seed
McNemar test count a task as passed by strict majority of its retained repeats
on that seed, as `bench compare` does for McNemar. With one attempt per task,
the seed rate is functional passes divided by retained tasks.

The Pass@1 point estimator is the same in all cases: average the retained
pass fractions across tasks on each seed, then weight seeds equally. The
95% interval uses the Wilson score formula for a single seed with one
attempt per task. Otherwise it uses a task-cluster percentile bootstrap
(2,000 draws, RNG seed 0). Tasks are the resampling unit because repeats
of a task are correlated and attempt-level intervals can be too narrow.
On a single seed the point estimate equals `bench report`'s pooled pass@1
when every task has the same number of retained attempts, and can differ
when those counts are unequal. With multiple seeds, equality with a pooled
rate also requires equal weighting across seeds. These comparisons assume
identical scored attempts: the matrix excludes infrastructure errors and
counts time-budget and unrecorded failures, shown under the table.

**Difference not established** means a claim condition failed. A tie group
collects mutually unestablished comparisons with the same established claim
relationships. Connected groups with missing links are shown as partial ties
(`partial_ties` in JSON) with the linked pairs listed. Every model has a standing,
and incomplete claims carry a
warning on the arrow. Pairs without retained tasks are **not evaluable**.
The per-pair MDE columns give planning gaps at 80% power for the retained
count and observed discordance, at both unadjusted alpha = 0.05 and alpha/m.
The latter is the conservative bound for a claim within the Holm family of
m pairs: its smallest p-value must be below alpha/m. These diagnostics leave
the verdict unchanged. When tasks are retained but the target power is
unattainable, the corresponding MDE is `unreachable` (`mde_unreachable` or
`mde_holm_unreachable` in JSON). The Holm-level value is `observed_mde_holm_pp`.
A not-established verdict gets an equality caveat when the gap is below the
Holm-level MDE or that MDE is unreachable.

Independently recompute the claim matrix with `python3 -m scripts.audit_independent --matrix A.jsonl B.jsonl`. Add `--report-json matrix.json` to check claim counts, p-values, gaps, Pass@1 and confidence intervals, seed-interval status and direction, verdicts, arrows, standing relations, and ties. Input order determines the model IDs; use the original order and the same `--primary-seed` override, if any. Otherwise the auditor selects the common first manifest seed, then 42 if present, then the smallest observed or planned seed. With more than 31 retained shared seeds it reports `not recomputed` for the interval and makes no arrow for the pair. It does not audit MDE or sensitivity analyses.

## Compare result files

Pass one local JSONL file per model from the same suite. Include all models in
the planned comparison so Holm uses the full set of pairs.

```sh
python3 -m bench compare A.jsonl B.jsonl
python3 -m bench compare A.jsonl B.jsonl C.jsonl --family-size 3 --json
```

Set `--family-size N` to the planned number of unordered file pairs (three
pairs for three files). The guard checks only the pair count implied by the
number of input files; it does not validate file identities, contents, or
membership in the planned family. A mismatch exits with status 2. When the flag
is omitted, Holm still uses all pairs from the supplied files, and human-readable
output includes a note on stderr. JSON rows without a p-value record
`family_size: null`; adjusted rows record the number of pairs. Each row records
`family_size_source` (`explicit` with the flag, `implicit` without it).

Each pair shows `b` (A alone passes), `c` (B alone passes), the exact `p`, the
Holm-adjusted `p_holm`, and `Δ` (A minus B in percentage points). The command
reports `significant` when `p_holm < 0.05`, and `not established` otherwise.
This verdict covers only the McNemar condition of the claim rule. Apply the
seed-interval condition separately when it applies. `compare` does not yet
report counts by status or the sensitivity analysis with ambiguous outcomes
excluded; recompute those separately.

The command pairs attempts by task ID, sampling seed, and repeat index. For
legacy rows it uses the seed from the request, result row, or manifest, in
that order. The manifest can identify the seed through a unique planned seed
for that task and repeat, or through a run-wide seed. When no source records
a sampling seed, the command uses the harness default of 42.
The manifest's task-selection seed does not enter the pairing key. A missing
repeat index means 0. Supply one final result per attempt after applying the
recorded retry policy. The command rejects duplicate result keys.

The command scores `score.status` and legacy fields using the primary scoring
rules above. A planned attempt with no result counts as FAIL after a
`time_budget` stop or when there is no recognized stop reason. The budget
bounds total run wall time: it covers per-attempt idle checks, model requests,
and host-side grading. HumanEval+ can use three sandbox runs of up to 90 s
wall time each; the first model on a cold cache pays for reference generation
(measured at up to about 10 s per task). To avoid that order dependence, use
[the reference verifier to pre-warm the cache](PUBLIC_BENCHMARKS.md#humaneval-reference-cache).

A `time_budget` stop is recorded when the budget is exhausted between attempts
or when a request times out at or after the deadline and the remaining budget
reduced its effective timeout below `--timeout`. The interrupted request keeps
its `infra_error` result row with `score.budget_interrupted: true`. The following
stop includes `interrupted` with `task`, `sampling_seed`, `repeat`, `elapsed_s`,
and `request_timeout_s`. Compare scores marked results as FAIL; `bench report`
counts them as attempted infrastructure errors, and the expanded publication
audit rejects traces with incomplete coverage or transport errors. Other request
timeouts stop for inspection, including when `--timeout` was the binding limit
and socket operations ran past the deadline. Plain `infra_error` results remain
excluded in compare. If both stop reasons occur in a trace,
`error_requires_inspection` takes precedence for unrun attempts, which are excluded.

A later budget stop leaves matched tasks in the claim seed's retained set.
The command warns on stderr and includes `time_budget_failures` for `a` and
`b` (zero if none) on each JSON row. Seed rows count only their sampling seed;
majority and mean summaries show run-wide counts. Counts include marked results
and attempts left unrun by the budget stop, even when their keys cannot be paired.
The manifest supplies planned keys through `attempts` or,
for legacy files, the declared task IDs, seeds, and repeat count. Legacy
planned keys can use sampling seeds observed in the results when the manifest
has none.

For each pair, the command retains tasks with a matched attempt on every
shared seed. A recorded infrastructure failure in either file drops the task
from all of that pair's analyses, even when its seed or repeat has no matching
key. An unrun attempt excluded after a recorded stop drops the task only when
its key is matched. Other attempts without a matched key are omitted.
The dropped count uses the union of task IDs in the two files, including
planned tasks. More than 5% dropped triggers `underpowered / incomplete`.
With no retained tasks the pair is unevaluable, `Δ` is unavailable, and `p=1`
keeps the pair in the Holm family.

With several seeds the command reports each seed and two summaries over the
matched attempts. Per-seed results with repeats and the aggregate `majority`
result use one vote per task, with PASS requiring more than half the attempts
to pass. The `mean` result reports only the average difference between the
models' per-task pass fractions (every task has equal weight). It is
descriptive: it has no counts, p-value or verdict, because the majority test
can point the other way. Holm runs separately across all model pairs for each
seed and for the majority summary.

With an even number of attempts a tie is FAIL, so with two seeds the majority
result means "passes on both". `Δ` for per-seed rows with repeats and for the
majority row is a difference of majority-vote pass rates, not of raw pass
rates; only the `mean` row averages raw pass fractions.

Every pair gets one row per seed plus the majority row, and Holm corrects only
across pairs. To stop anyone picking the seed that came out significant,
`--primary-seed N` (default: the first sampling seed all manifests agree on,
else 42, else the smallest seed; independent of file order) marks that seed's rows `CLAIM` (`role: "claim"` in JSON); all other
rows are `sensitivity`. Only the claim rows support the protocol's claim.

Two files with no sampling seed in common cannot be paired and are an error.
`compare` warns on stderr when two manifests plan different task sets or use
different protocols; check `dropped` before trusting such a comparison. An
unknown `score.status` is an error, and a legacy `"error": null` is not a
runner error. `unevaluable` marks pairs with no retained task in the JSON
output. `compare` warns when a file has planned attempts with no result and no
recorded stop: a run killed halfway is scored FAIL for those attempts, not
excluded. It also warns when a file has no manifest suite.
The protocol's claim uses the designated primary seed with one outcome per
task. The other seed results and summaries describe sensitivity to sampling.

## Monte-Carlo verification (seed 289, 10,000 repeats)

Regenerate the planning tables and run the Monte Carlo check from the repo root.

```sh
python3 scripts/mde.py
python3 scripts/mde.py --simulate 10000
```

For each numeric MDE and sample-size target, the simulation draws `D` and `B`.
It reports the fraction of exact tests that reject at the planned gap and at
a zero gap. For `N` repeats per hypothesis, the command exits nonzero if any
scenario has empirical power below 75% or a false-positive rate above
`0.05 + 3 × sqrt(0.05 × 0.95 / N)`. The square-root term is the standard
error at a 5% false-positive rate.

The following table is the output from `python3 scripts/mde.py --simulate 10000`
under Python 3.12.3.

| Scenario | n | Discordance | Gap (pp) | Power | False positive |
| --- | ---: | ---: | ---: | ---: | ---: |
| HumanEval+ | 164 | 10% | 7.04 | 79.97% | 2.76% |
| HumanEval+ | 164 | 20% | 10.12 | 80.33% | 2.69% |
| HumanEval+ | 164 | 30% | 12.28 | 79.69% | 3.35% |
| BFCL | 100 | 10% | 8.85 | 79.87% | 2.02% |
| BFCL | 100 | 20% | 12.78 | 79.85% | 3.18% |
| BFCL | 100 | 30% | 15.86 | 80.03% | 3.09% |
| BFCL | 500 | 10% | 4.07 | 79.72% | 3.93% |
| BFCL | 500 | 20% | 5.75 | 79.53% | 3.99% |
| BFCL | 500 | 30% | 7.02 | 79.84% | 3.99% |
| assist-mini | 32 | 30% | 26.67 | 79.65% | 2.04% |
| assist-mini | 150 | 10% | 7.35 | 80.05% | 2.81% |
| assist-mini | 150 | 20% | 10.59 | 80.61% | 2.95% |
| assist-mini | 150 | 30% | 12.85 | 79.24% | 3.44% |
| assist-mini | 200 | 10% | 6.41 | 80.08% | 3.23% |
| assist-mini | 200 | 20% | 9.12 | 79.26% | 3.34% |
| assist-mini | 200 | 30% | 11.13 | 80.74% | 3.80% |
| 5 pp target | 337 | 10% | 5.00 | 80.48% | 3.30% |
| 10 pp target | 78 | 10% | 10.00 | 80.46% | 1.72% |
| 5 pp target | 658 | 20% | 5.00 | 80.18% | 4.06% |
| 10 pp target | 168 | 20% | 10.00 | 80.56% | 3.44% |
| 5 pp target | 975 | 30% | 5.00 | 79.65% | 4.40% |
| 10 pp target | 249 | 30% | 10.00 | 81.01% | 3.94% |
