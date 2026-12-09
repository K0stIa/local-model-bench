"""Proportion intervals and exact paired comparisons of benchmark JSONL runs."""

from collections import defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
from functools import cache
from itertools import combinations, product
import json
from math import cos, expm1, fsum, isclose, log, log1p, pi, sin, sqrt, tan
from pathlib import Path
from random import Random
from statistics import NormalDist, fmean, quantiles, stdev
from typing import Iterable

from .client import DEFAULT_SAMPLING_SEED
from .status import EXCLUDED, Status, result_status


ALPHA = 0.05
Attempt = tuple[str, int, int]
Outcome = bool | None  # None is an excluded attempt.
PairedTasks = dict[str, list[tuple[bool, bool]]]


def wilson_interval(successes: int, n: int, confidence: float = 0.95) -> tuple[float, float] | None:
    """Return the two-sided Wilson score interval, or None for zero trials.

    Counts must be integers with 0 <= successes <= n. Confidence must be
    strictly between 0 and 1. Invalid inputs raise ValueError.
    """
    if type(successes) is not int or type(n) is not int or not 0 <= successes <= n:
        raise ValueError('require integer counts 0 <= successes <= n')
    if not isinstance(confidence, (int, float)) or not 0 < confidence < 1:
        raise ValueError('confidence must be between 0 and 1')
    if n == 0:
        return None

    # The lower tail stays representable when the upper tail rounds to 1.
    z = -NormalDist().inv_cdf((1 - confidence) / 2)
    rate = successes / n
    adjustment = z ** 2 * (1 / n)
    scale = 1 + adjustment
    center = (rate + adjustment / 2) / scale
    variance = rate * ((n - successes) / n)
    half_width = sqrt(adjustment * (variance + adjustment / 4)) / scale
    low = max(0.0, center - half_width) if successes else 0.0
    high = min(1.0, center + half_width) if successes < n else 1.0
    return low, high


def exact_binomial_test(k: int, n: int) -> float:
    """Return the two-sided p-value for Binomial(n, 0.5)."""
    if type(k) is not int or type(n) is not int or not 0 <= k <= n:
        raise ValueError('require integer counts 0 <= k <= n')
    # Sum the binomial coefficients as integers before dividing by 2**n.
    # Starting with floating-point mass 2**(-n) underflows for large n.
    tail = min(k, n - k)
    if tail == n // 2:
        return 1.0
    coefficient = cumulative = 1
    for i in range(1, tail + 1):
        coefficient = coefficient * (n - i + 1) // i
        cumulative += coefficient
    return (2 * cumulative) / (1 << n)


def mcnemar(b: int, c: int) -> float:
    """Return the exact two-sided McNemar p-value for discordant counts b, c."""
    if type(b) is not int or type(c) is not int or min(b, c) < 0:
        raise ValueError('discordant counts must be nonnegative integers')
    return exact_binomial_test(b, b + c)


def holm(pvalues: Iterable[float]) -> list[float]:
    """Return Holm-adjusted p-values in the input order."""
    values = list(pvalues)
    if any(not 0 <= p <= 1 for p in values):
        raise ValueError('p-values must be between 0 and 1')
    adjusted = [0.0] * len(values)
    running_max = 0.0
    for rank, index in enumerate(sorted(range(len(values)), key=values.__getitem__)):
        running_max = max(running_max, (len(values) - rank) * values[index])
        adjusted[index] = min(1.0, running_max)
    return adjusted


@dataclass
class Run:
    path: Path
    suite: str | None
    attempts: dict[Attempt, Outcome]
    planned_tasks: frozenset[str] = frozenset()
    protocol: str | None = None
    first_seed: int | None = None  # first entry of the manifest's sampling_seeds, if any
    unrecorded: int = 0  # planned attempts with no result and no recorded stop (scored FAIL)
    unrun_exclusions: frozenset[Attempt] = frozenset()
    time_budget_failures: int = 0
    budget_failures_by_seed: dict[int, int] = field(default_factory=dict)
    unknown_stop_reasons: tuple[str, ...] = ()

    @property
    def seeds(self) -> set[int]:
        return {seed for _, seed, _ in self.attempts}


@dataclass
class Comparison:
    file_a: str
    file_b: str
    analysis: str
    sampling_seed: int | None
    b: int | None
    c: int | None
    p: float | None
    delta_pp: float | None
    retained: int
    dropped: int
    p_holm: float | None = 1.0
    role: str = 'sensitivity'  # 'claim' for the primary seed, otherwise 'sensitivity'

    @property
    def unevaluable(self) -> bool:
        return not self.retained

    @property
    def verdict(self) -> str:
        """The mean summary is descriptive: it has no test, so no verdict."""
        if self.p_holm is None:
            return 'descriptive'
        return 'significant' if self.p_holm < ALPHA else 'not established'

    @property
    def incomplete(self) -> bool:
        return self.dropped * 20 > self.retained + self.dropped


def _status_outcome(status: object, where: str) -> Outcome:
    """Score one recorded status: PASS, FAIL, or None when excluded (infra_error)."""
    if status not in tuple(Status):
        raise ValueError(f'{where}: unknown score.status {status!r}')
    return None if status == Status.INFRA_ERROR else status == Status.PASS


def _attempt_key(task: str, seed: int, repeat: int) -> Attempt:
    if not isinstance(task, str) or not task:
        raise ValueError('expected a task ID')
    if type(seed) is not int or type(repeat) is not int or repeat < 0:
        raise ValueError('expected an integer sampling seed and nonnegative integer repeat')
    return task, seed, repeat


def _manifest_seeds(manifest: dict,
                    fallback: Iterable[int] = (DEFAULT_SAMPLING_SEED,)) -> list[int]:
    if 'sampling_seeds' in manifest:
        return manifest['sampling_seeds']
    seed = (manifest.get('generation') or {}).get('seed')
    if seed is None:
        seed = (manifest.get('profile') or {}).get('seed')
    return list(fallback) if seed is None else [seed]


def pass_at_k(task_counts: dict[str, tuple[int, int]], k: int) -> float | None:
    """Estimate pass@k from (attempts, passes) per task; require k for every task."""
    if type(k) is not int or k < 1:
        raise ValueError('k must be a positive integer')
    if any(type(n) is not int or type(c) is not int or not 0 <= c <= n
           for n, c in task_counts.values()):
        raise ValueError('require counts 0 <= passes <= attempts')
    if not task_counts or any(n < k for n, _ in task_counts.values()):
        return None

    def estimate(n, c):
        if n - c < k:
            return 1.0
        # Chen et al. (2021): 1 minus the probability of drawing only failures.
        # Accumulate the log of the product to preserve small pass probabilities.
        if k == 1 or c == 0:
            return c / n
        log_failure = fsum(
            log1p(-c / remaining) if c <= remaining // 2
            else log((remaining - c) / remaining)
            for remaining in range(n - k + 1, n + 1)
        )
        return -expm1(log_failure)

    return fmean(estimate(n, c) for n, c in task_counts.values())


def _task_bootstrap(by_seed, tasks, samples, seed):
    if not tasks:
        return None, 0
    rng = Random(seed)
    estimates = []
    size = len(tasks)
    if all(len(rates) == size for rates in by_seed.values()):
        task_means = [fmean(rates[task] for rates in by_seed.values()) for task in tasks]
        for _ in range(samples):
            estimates.append(fmean(rng.choices(task_means, k=size)))
    else:
        # Each vector holds the precomputed pass/count ratio per task. Zero
        # coverage is distinct from a covered task with zero passes.
        vectors = [tuple(rates.get(task) for task in tasks) for rates in by_seed.values()]
        population = range(size)
        for _ in range(samples):
            draw = rng.choices(population, k=size)
            seed_means = []
            for vector in vectors:
                values = [vector[i] for i in draw if vector[i] is not None]
                if values:
                    seed_means.append(fmean(values))
            if seed_means:
                estimates.append(fmean(seed_means))
    used = len(estimates)
    if used < max(2, samples // 2):
        return None, used
    percentiles = quantiles(estimates, n=40, method='inclusive')
    return (percentiles[0], percentiles[-1]), used


def _planned_seed_entries(manifest):
    entries = manifest.get('attempts')
    if not isinstance(entries, list):
        return
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        try:
            yield _attempt_key(entry.get('task'), entry.get('seed'), entry.get('repeat', 0))
        except ValueError:
            continue


def summarize_seeds(rows: Iterable[dict], *, bootstrap_samples: int = 2000,
                    seed: int = 0) -> dict:
    """Summarize functional pass@1 over recorded tasks, equally weighting seeds."""
    if type(bootstrap_samples) is not int or bootstrap_samples < 2:
        raise ValueError('bootstrap_samples must be an integer of at least 2')
    manifest = {}
    planned_seeds = defaultdict(set)
    outcomes = defaultdict(lambda: defaultdict(list))
    for index, row in enumerate(rows):
        if row.get('type') == 'manifest':
            manifest = row
            for task, planned_seed, repeat in _planned_seed_entries(manifest):
                planned_seeds[task, repeat].add(planned_seed)
        if row.get('type') != 'result' or result_status(row) in EXCLUDED:
            continue
        task = row.get('task')
        sampling_seed = row.get('sampling_seed')
        if sampling_seed is None:
            sampling_seed = (row.get('request') or {}).get('seed', row.get('seed'))
        if sampling_seed is None:
            fallback = (DEFAULT_SAMPLING_SEED,) if manifest else ()
            seeds = planned_seeds.get((task, row.get('repeat', 0))) or _manifest_seeds(manifest, fallback)
            sampling_seed = next(iter(seeds)) if len(seeds) == 1 else None
        # Legacy report inputs may lack task IDs; each such row is its own task.
        task_key = (task is None, index if task is None else task)
        outcomes[sampling_seed][task_key].append(bool(row.get('score', {}).get('functional_pass')))

    by_seed = {key: {task: fmean(values) for task, values in outcomes[key].items()}
               for key in sorted(outcomes, key=lambda key: (key is None, key))}
    tasks = sorted({task for rates in by_seed.values() for task in rates})
    per_seed = [dict(sampling_seed=key, pass_at_1=fmean(rates.values()), n_tasks=len(rates))
                for key, rates in by_seed.items()]
    rates = [item['pass_at_1'] for item in per_seed]
    interval, used = _task_bootstrap(by_seed, tasks, bootstrap_samples, seed)
    reason = None
    if interval is None:
        reason = 'insufficient usable draws' if tasks else 'no retained tasks'
    return {
        'per_seed': per_seed,
        'mean': fmean(rates) if rates else None,
        'bootstrap_ci': interval,
        'bootstrap_draws_requested': bootstrap_samples,
        'bootstrap_draws_used': used,
        'bootstrap_ci_unavailable_reason': reason,
        'seed_sd': stdev(rates) if len(rates) > 1 else None,
        'seed_range': (min(rates), max(rates)) if len(rates) > 1 else None,
        'n_tasks': len(tasks),
        'n_seeds': len(rates),
        'method': '95% task-cluster percentile bootstrap; seed spread is model noise',
    }


def read_run(path: Path, *, exclude_ambiguous: bool = False) -> Run:
    """Read one run and score missing planned attempts using its stop reason."""
    manifest = {}
    attempts: dict[Attempt, Outcome] = {}
    planned_seeds: dict[tuple[str, int], set[int]] = {}
    missing_outcome: Outcome = False
    budget_stopped = False
    unrecorded = 0
    budget_failures_by_seed: dict[int, int] = {}
    unknown_stop_reasons: set[str] = set()
    unrun_exclusions = set()
    with path.open(encoding='utf-8') as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError('expected a JSON object')
                if row.get('type') == 'manifest':
                    if manifest or attempts:
                        raise ValueError('expected one manifest before the result rows')
                    manifest = row
                    for entry in manifest.get('attempts', []):
                        task, seed, repeat = _attempt_key(entry.get('task'), entry.get('seed'),
                                                          entry.get('repeat', 0))
                        planned_seeds.setdefault((task, repeat), set()).add(seed)
                    continue
                if row.get('type') == 'stop':
                    reason = row.get('reason')
                    if reason == 'error_requires_inspection':
                        missing_outcome = None
                    elif reason == 'time_budget':
                        budget_stopped = True
                    else:
                        unknown_stop_reasons.add(repr(reason))
                    continue
                if row.get('type') != 'result':
                    continue

                task, repeat = row.get('task'), row.get('repeat', 0)
                seed = row.get('sampling_seed')
                if seed is None:
                    seed = (row.get('request') or {}).get('seed', row.get('seed'))
                if seed is None:
                    seeds = planned_seeds.get((task, repeat)) or _manifest_seeds(manifest)
                    if len(seeds) != 1:
                        raise ValueError('result row is missing its sampling seed')
                    seed = next(iter(seeds))
                key = _attempt_key(task, seed, repeat)
                if key in attempts:
                    raise ValueError(f'duplicate attempt {key!r}')

                score = row.get('score', {})
                if score.get('budget_interrupted') is True:
                    attempts[key] = False
                    budget_failures_by_seed[seed] = budget_failures_by_seed.get(seed, 0) + 1
                elif 'status' in score:
                    status = score['status']
                    attempts[key] = (None if exclude_ambiguous and status == Status.UNKNOWN
                                     else _status_outcome(status, 'result row'))
                else:
                    # A legacy runner error is an infrastructure failure; "error": null is not.
                    attempts[key] = None if row.get('error') is not None else score.get('functional_pass') is True
            except (AttributeError, TypeError, ValueError) as exc:
                raise ValueError(f'{path}:{number}: {exc}') from exc

    try:
        if 'attempts' in manifest:
            planned = ((task, seed, repeat) for (task, repeat), seeds in planned_seeds.items()
                       for seed in seeds)
        elif 'task_ids' in manifest:
            observed = {seed for _, seed, _ in attempts}
            seeds = _manifest_seeds(manifest, observed or (DEFAULT_SAMPLING_SEED,))
            planned = (_attempt_key(task, seed, repeat) for task, seed, repeat in product(
                manifest['task_ids'], seeds, range(manifest.get('repeat', 1)),
            ))
        else:
            planned = ()
        for key in planned:
            if key not in attempts:
                if missing_outcome is None:
                    unrun_exclusions.add(key)
                elif budget_stopped:
                    seed = key[1]
                    budget_failures_by_seed[seed] = budget_failures_by_seed.get(seed, 0) + 1
                else:
                    unrecorded += 1
            outcome = None if exclude_ambiguous and not budget_stopped else missing_outcome
            attempts.setdefault(key, outcome)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(f'{path}: invalid manifest: {exc}') from exc
    suite = manifest.get('suite')
    if suite is not None and not isinstance(suite, str):
        raise ValueError(f'{path}: expected a suite name in the manifest')
    return Run(path, suite, attempts, planned_tasks=frozenset(manifest.get('task_ids') or ()),
               protocol=manifest.get('protocol'), unrecorded=unrecorded,
               first_seed=(_manifest_seeds(manifest, ())[:1] or [None])[0],
               unrun_exclusions=frozenset(unrun_exclusions),
               time_budget_failures=sum(budget_failures_by_seed.values()),
               budget_failures_by_seed=budget_failures_by_seed,
               unknown_stop_reasons=tuple(sorted(unknown_stop_reasons)))


def pair_tasks(a: Run, b: Run) -> dict[int, PairedTasks]:
    """Pair by task, sampling seed and repeat on a common retained task set."""
    by_seed: dict[int, PairedTasks] = {seed: {} for seed in a.seeds & b.seeds}
    matched = a.attempts.keys() & b.attempts.keys()
    excluded = {key[0] for run in (a, b) for key, outcome in run.attempts.items()
                if outcome is None and (key in matched or key not in run.unrun_exclusions)}
    for key in matched:
        task, seed, _ = key
        if task not in excluded:
            by_seed[seed].setdefault(task, []).append((a.attempts[key], b.attempts[key]))

    if not by_seed:
        return by_seed
    retained = set.intersection(*(set(tasks) for tasks in by_seed.values()))
    return {seed: {task: tasks[task] for task in retained} for seed, tasks in by_seed.items()}


def _compare_tasks(a: Run, b: Run, analysis: str, seed: int | None,
                   tasks: PairedTasks, total: int) -> Comparison:
    a_only = b_only = 0
    mean_gap = Fraction(0)
    descriptive = analysis == 'mean'
    for attempts in tasks.values():
        left, right = zip(*attempts)
        left_passes, right_passes = sum(left), sum(right)
        count = len(attempts)
        left_pass, right_pass = 2 * left_passes > count, 2 * right_passes > count
        a_only += left_pass and not right_pass
        b_only += right_pass and not left_pass
        if descriptive:
            mean_gap += Fraction(left_passes - right_passes, count)
    gap = mean_gap if descriptive else a_only - b_only
    retained = len(tasks)
    delta = float(100 * gap / retained) if retained else None
    if descriptive:
        # The mean gap has no test of its own; running McNemar on majority votes
        # would pair a mean Δ with a verdict that can point the other way.
        return Comparison(str(a.path), str(b.path), analysis, seed, None, None, None, delta,
                          retained, total - retained, p_holm=None)
    return Comparison(str(a.path), str(b.path), analysis, seed, a_only, b_only,
                      mcnemar(a_only, b_only), delta, retained, total - retained)


@cache
def _student_t_975(df: int) -> float:
    """Invert the central t probability using x = sqrt(df) * tan(theta)."""
    def central(theta):
        # Integral of cos(theta)**(df-1), divided by its integral to pi/2.
        power = (df - 1) % 2
        numerator = sin(theta) if power else theta
        denominator = 1.0 if power else pi / 2
        for k in range(power + 2, df, 2):
            numerator = ((k - 1) * numerator + sin(theta) * cos(theta)**(k - 1)) / k
            denominator *= (k - 1) / k
        return numerator / denominator

    low, high = 0.0, pi / 2
    for _ in range(55):
        middle = (low + high) / 2
        if central(middle) < 0.95:
            low = middle
        else:
            high = middle
    return sqrt(df) * tan((low + high) / 2)


def seed_interval_condition(a: Run, b: Run, primary_seed: int | None) -> dict:
    """Evaluate between-seed separation on the same tasks and outcomes as McNemar."""
    paired = pair_tasks(a, b)
    seeds = sorted(seed for seed, tasks in paired.items() if tasks)
    result = dict(seeds=seeds, intervals=None, higher=None,
                  status='not applicable: fewer than 3 retained shared seeds')
    if len(seeds) < 3:
        return result
    if primary_seed not in seeds:
        return dict(result, status='not applicable: primary seed has no retained pairs')
    intervals = []
    for side in (0, 1):
        rates = []
        for seed in seeds:
            tasks = paired[seed]
            passes = sum(2 * sum(pair[side] for pair in attempts) > len(attempts)
                         for attempts in tasks.values())
            rates.append(passes / len(tasks))
        spread = stdev(rates)
        if spread == 0:
            return dict(result, status='seed variance not observed')
        mean = fmean(rates)
        half = _student_t_975(len(seeds) - 1) * spread / sqrt(len(seeds))
        intervals.append([mean - half, mean + half])
    left, right = sorted(intervals)
    separated = left[1] < right[0] and not isclose(left[1], right[0], abs_tol=1e-14, rel_tol=0)
    higher = ('a' if right is intervals[0] else 'b') if separated else None
    return dict(result, intervals=intervals, higher=higher,
                status='separated' if separated else 'overlap')


def default_primary_seed(runs: list[Run]) -> int | None:
    """The manifests' common first sampling seed, else 42 if present, else the smallest seed.

    Independent of the order of the files: when the manifests disagree about the first seed the
    default falls back to 42 / the smallest seed (and `comparability_warnings` says so).
    """
    seeds = set().union(*(run.seeds for run in runs))
    firsts = {run.first_seed for run in runs if run.first_seed is not None}
    if len(firsts) == 1 and firsts <= seeds:
        return firsts.pop()
    return DEFAULT_SAMPLING_SEED if DEFAULT_SAMPLING_SEED in seeds else min(seeds, default=None)


def compare_runs(runs: list[Run], primary_seed: int | None = None, *,
                 allow_unpaired: bool = False) -> list[Comparison]:
    """Compare all unordered run pairs, applying Holm within each analysis.

    Only the primary seed's rows are marked `claim`; every other row is `sensitivity`.
    """
    if len(runs) < 2:
        raise ValueError('compare requires at least two JSONL files')
    if len({run.suite for run in runs if run.suite is not None}) > 1:
        raise ValueError('compare requires runs from the same suite')

    for a, b in combinations(runs, 2):
        if not allow_unpaired and not a.seeds & b.seeds:
            raise ValueError(f'{a.path} and {b.path} share no sampling seed '
                             f'({sorted(a.seeds)} vs {sorted(b.seeds)}); the runs cannot be paired')
    seeds = sorted(set().union(*(run.seeds for run in runs)))
    families = {(analysis, None): [] for analysis in ('majority', 'mean')} if len(seeds) > 1 else {}
    families.update({('seed', seed): [] for seed in seeds or [None]})
    for a, b in combinations(runs, 2):
        by_seed = pair_tasks(a, b)
        total = len({task for task, _, _ in a.attempts.keys() | b.attempts.keys()})
        aggregate: PairedTasks = {}
        if len(seeds) > 1:
            for tasks in by_seed.values():
                for task, attempts in tasks.items():
                    aggregate.setdefault(task, []).extend(attempts)
        for (analysis, seed), family in families.items():
            tasks = by_seed.get(seed, {}) if analysis == 'seed' else aggregate
            family.append(_compare_tasks(a, b, analysis, seed, tasks, total))

    if primary_seed is None:
        primary_seed = default_primary_seed(runs)
    elif primary_seed not in seeds:
        raise ValueError(f'--primary-seed {primary_seed} is not a sampling seed of any run ({seeds})')
    comparisons = []
    for (analysis, seed), family in families.items():
        if analysis == 'seed' and seed == primary_seed:
            for comparison in family:
                comparison.role = 'claim'
        if family and family[0].p is None:
            comparisons.extend(family)
            continue
        for comparison, adjusted in zip(family, holm(row.p for row in family)):
            comparison.p_holm = adjusted
            comparisons.append(comparison)
    return comparisons


def comparability_warnings(runs: list[Run]) -> list[str]:
    """Describe differences that make a pairing suspect (different tasks or protocols)."""
    warnings = []
    if len({run.first_seed for run in runs if run.first_seed is not None}) > 1:
        warnings.append('manifests list different first sampling seeds; the default claim seed is '
                        f'{default_primary_seed(runs)} (pass --primary-seed to choose)')
    for run in runs:
        if run.unrecorded and run.unknown_stop_reasons:
            reasons = ', '.join(run.unknown_stop_reasons)
            warnings.append(f'{run.path}: unrecognized stop reason(s) {reasons}; '
                            f'{run.unrecorded} unrun attempts scored FAIL')
        elif run.unrecorded:
            warnings.append(f'{run.path}: {run.unrecorded} planned attempts have no result and no '
                            'recorded stop (a crashed run?); scored FAIL')
        if run.time_budget_failures:
            warnings.append(f'{run.path}: {run.time_budget_failures} attempts interrupted or left unrun '
                            'by time_budget; scored FAIL')
        if run.suite is None:
            warnings.append(f'{run.path}: no manifest suite, so the suites cannot be checked')
    for a, b in combinations(runs, 2):
        if a.planned_tasks and b.planned_tasks and a.planned_tasks != b.planned_tasks:
            warnings.append(f'{a.path} and {b.path} planned different task sets '
                            f'({len(a.planned_tasks - b.planned_tasks)} only in the first, '
                            f'{len(b.planned_tasks - a.planned_tasks)} only in the second)')
        if a.protocol != b.protocol and None not in (a.protocol, b.protocol):
            warnings.append(f'{a.path} and {b.path} used different protocols '
                            f'({a.protocol!r} vs {b.protocol!r})')
    return warnings
