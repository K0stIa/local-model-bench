# Statistical comparison protocol

This is the adopted default for new benchmark data. Kostia can change the
default before data collection. Record the suite, task IDs, model roster,
scoring rule, matched seeds, primary seed, and any retry policy before the run.

## When to claim a difference

Claim a difference only when both conditions hold for the same model pair and
suite.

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
   compute one pass@1 fraction per seed as the number of functional passes
   divided by the number of retained tasks. Use the same task IDs for every
   seed and both models in the pair. Form a two-sided 95% Student t interval
   as `mean ± t_(0.975, k−1) × s / sqrt(k)`, where `k` is the seed count and
   `s` is the sample standard deviation of the `k` fractions. Endpoints
   that touch count as overlap.

Otherwise report **difference not established**. The primary seed gives one
paired observation per task for McNemar. The t interval uses variability
between seed means on the fixed task set. Its critical value accounts for
estimating the variance from few independent seeds, assuming the seed means
are approximately normal. Three seeds give a limited estimate of that variance.

## Timeouts and infrastructure errors

Keep `timeout` and `infra_error` as explicit statuses. A completed, valid grade
supplies a pass or fail. A timeout or infrastructure error supplies neither.
Apply the recorded retry policy with the same task, seed, and configuration,
and keep the original statuses in the audit record. Exclude unresolved outcomes
from scoring. If either model lacks a valid grade for a task on any of the
planned seeds, drop that task from the paired test and both models' seed
intervals. Report the counts of timeouts, infrastructure errors, and missing
outcomes by model and seed, plus the retained task count for each pair. The
comparison describes the retained tasks. If none remain, report the pair as
unevaluable.

## Minimum detectable effect and sample size

The minimum detectable effect (MDE) is the smallest absolute pass@1 gap with
80% power for one exact two-sided McNemar test at α = 0.05. The planning
assumptions are independent matched tasks and discordance fractions of 10%,
20%, and 30%. Use these fractions as planning scenarios.
Here `n` counts complete pairs of tasks or benchmark cases on one seed.
Holm correction and seed-interval separation can reduce the probability of a
claim below the power in the table.

MDE in percentage points (pp) by assumed discordant-pair fraction. The table
rounds up to 0.01 pp. `unreachable` means that even a gap equal to the
discordance fraction falls short of 80% power. The expansion targets are at
least 500 BFCL cases and 150 to 200 assist-mini cases.

| Suite | n | 10% | 20% | 30% |
| --- | ---: | ---: | ---: | ---: |
| HumanEval+ | 164 | 7.04 | 10.12 | 12.28 |
| BFCL | 100 | 8.85 | 12.78 | 15.86 |
| BFCL | 500 | 4.07 | 5.75 | 7.02 |
| assist-mini | 32 | unreachable | unreachable | 26.67 |
| assist-mini | 150 | 7.35 | 10.59 | 12.85 |
| assist-mini | 200 | 6.41 | 9.12 | 11.13 |

The minimum sample sizes are the first `n` to reach 80% power for the given gap.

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

Regenerate the tables and run the synthetic Monte Carlo check from the repo root.

```sh
python3 scripts/mde.py
python3 scripts/mde.py --simulate 10000
```

For each numeric MDE and each sample-size target, the simulation draws `D`
and `B` using the fixed seed 289. It reports the fraction of exact tests
that reject at the planned gap and at a zero gap. The validation targets are
at least 75% empirical power and approximately 5% or fewer false positives
in 10,000 repeats per hypothesis. Published aggregate results alone lack
the paired observations and repeated seeds needed to apply the claim rule.
