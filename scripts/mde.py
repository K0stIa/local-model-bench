"""Plan sample sizes for a single exact two-sided McNemar test."""

import argparse
from fractions import Fraction
from functools import cache
from math import ceil, sqrt, sumprod
from random import Random


ALPHA = Fraction(1, 20)
TARGET_POWER = 0.80
MIN_SIMULATED_POWER = 0.75
SIMULATION_SEED = 289
DISCORDANCE_FRACTIONS = (0.10, 0.20, 0.30)
TARGET_GAPS = (0.05, 0.10)
BENCHMARK_SIZES = (
    ('HumanEval+', 164),
    ('BFCL', 100),
    ('BFCL', 500),
    ('assist-mini', 32),
    ('assist-mini', 150),
    ('assist-mini', 200),
)


def _binomial_pmf(n: int, p: float) -> list[float]:
    """Return the masses for 0 through n successes in Binomial(n, p)."""
    if p == 0:
        return [1.0] + [0.0] * n
    if p == 1:
        return [0.0] * n + [1.0]

    # Start at the mode with relative mass 1 to avoid underflow at either end.
    odds = p / (1 - p)
    mode = int((n + 1) * p)
    masses = [0.0] * (n + 1)
    masses[mode] = 1.0
    for k in range(mode, 0, -1):
        masses[k - 1] = masses[k] * k / ((n - k + 1) * odds)
    for k in range(mode, n):
        masses[k + 1] = masses[k] * (n - k) * odds / (k + 1)
    total = sum(masses)
    return [mass / total for mass in masses]


@cache
def _rejection_cutoff(discordant: int, *, alpha: Fraction = ALPHA) -> int:
    """Return the largest count in the lower rejection tail, or -1."""
    coefficient = 1
    cumulative = 0
    for k in range(discordant // 2 + 1):
        cumulative += coefficient
        # Compare twice the Binomial(discordant, 0.5) tail to alpha exactly.
        if 2 * cumulative * alpha.denominator >= (1 << discordant) * alpha.numerator:
            return k - 1
        coefficient = coefficient * (discordant - k) // (k + 1)
    raise AssertionError('The lower tail reaches at least 0.5 at the median')


def _conditional_power(discordant: int, win_probability: float, *, alpha: Fraction = ALPHA) -> float:
    cutoff = _rejection_cutoff(discordant, alpha=alpha)
    if cutoff < 0:
        return 0.0
    masses = _binomial_pmf(discordant, win_probability)
    return sum(masses[:cutoff + 1]) + sum(masses[discordant - cutoff:])


def _win_probability(discordance: float, gap: float) -> float:
    if not 0 <= gap <= discordance <= 1:
        raise ValueError('require 0 <= gap <= discordance <= 1')
    if discordance == 0:
        return 0.5
    return (1 + gap / discordance) / 2


def exact_power(n: int, discordance: float, gap: float, *, alpha: Fraction = ALPHA) -> float:
    """Compute the rejection probability, including under the null (gap=0)."""
    if n < 1:
        raise ValueError('n must be positive')
    win_probability = _win_probability(discordance, gap)
    conditional = [_conditional_power(d, win_probability, alpha=alpha) for d in range(n + 1)]
    return sumprod(_binomial_pmf(n, discordance), conditional)


def minimum_detectable_effect(n: int, discordance: float, *, alpha: Fraction = ALPHA) -> float | None:
    """Return the smallest gap on a 0.01 pp grid with 80% power, capped at q."""
    if exact_power(n, discordance, discordance, alpha=alpha) < TARGET_POWER:
        return None

    # For a fixed n and discordance, power increases with the absolute gap.
    low, high = 0, ceil(discordance * 10_000)
    while high - low > 1:
        middle = (low + high) // 2
        if exact_power(n, discordance, middle / 10_000, alpha=alpha) >= TARGET_POWER:
            high = middle
        else:
            low = middle
    return min(discordance, high / 10_000)


def minimum_sample_size(discordance: float, gap: float, max_n: int = 100_000) -> int:
    """Return the first n reaching 80% power, or raise ValueError at the limit."""
    win_probability = _win_probability(discordance, gap)
    if gap == 0:
        raise ValueError('the target gap must be positive')

    # Reuse the conditional power for D=d as n grows. Scan n because the
    # rejection cutoffs are discrete and power need not increase at each n.
    conditional = [0.0]
    for n in range(1, max_n + 1):
        conditional.append(_conditional_power(n, win_probability))
        if sumprod(_binomial_pmf(n, discordance), conditional) >= TARGET_POWER:
            return n
    raise ValueError(f'{TARGET_POWER:.0%} power was not reached by max_n={max_n}')


def simulate(n: int, discordance: float, gap: float, repeats: int, rng: Random) -> float:
    """Draw paired outcomes and return the fraction rejected by the exact test."""
    if n < 1 or repeats < 1:
        raise ValueError('n and repeats must be positive')
    win_probability = _win_probability(discordance, gap)
    rejected = 0
    for _ in range(repeats):
        discordant = rng.binomialvariate(n, discordance)
        wins = rng.binomialvariate(discordant, win_probability)
        rejected += min(wins, discordant - wins) <= _rejection_cutoff(discordant)
    return rejected / repeats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--simulate', type=int, metavar='N', help='run N repetitions per scenario and hypothesis')
    args = parser.parse_args()
    if args.simulate is not None and args.simulate < 1:
        parser.error('--simulate must be positive')

    print(f'Exact two-sided McNemar, alpha = {float(ALPHA):.2f}, {TARGET_POWER:.0%} power (single pair).')
    print('Minimum detectable effect (pp) by assumed discordant-pair fraction.\n')
    discordances = ' | '.join(f'{q:.0%}' for q in DISCORDANCE_FRACTIONS)
    print(f'| Suite | n | {discordances} |')
    print('| --- | ---: | ---: | ---: | ---: |')
    scenarios = []
    for suite, n in BENCHMARK_SIZES:
        cells = []
        for discordance in DISCORDANCE_FRACTIONS:
            gap = minimum_detectable_effect(n, discordance)
            if gap is None:
                cells.append('unreachable')
            else:
                cells.append(f'{100 * gap:.2f}')
                scenarios.append((suite, n, discordance, gap))
        print(f'| {suite} | {n} | {" | ".join(cells)} |')

    print('\nMinimum matched sample size by target gap.\n')
    print('| Discordance | n for 5 pp | n for 10 pp |')
    print('| --- | ---: | ---: |')
    for discordance in DISCORDANCE_FRACTIONS:
        sizes = []
        for gap in TARGET_GAPS:
            n = minimum_sample_size(discordance, gap)
            sizes.append(str(n))
            scenarios.append((f'{100 * gap:g} pp target', n, discordance, gap))
        print(f'| {discordance:.0%} | {" | ".join(sizes)} |')

    if args.simulate is not None:
        print(f'\nMonte Carlo with {args.simulate} repeats per hypothesis (seed {SIMULATION_SEED}).\n')
        print('| Scenario | n | Discordance | Gap (pp) | Power | False positive |')
        print('| --- | ---: | ---: | ---: | ---: | ---: |')
        rng = Random(SIMULATION_SEED)
        alpha = float(ALPHA)
        false_positive_limit = alpha + 3 * sqrt(alpha * (1 - alpha) / args.simulate)
        failures = []
        for scenario, n, discordance, gap in scenarios:
            power = simulate(n, discordance, gap, args.simulate, rng)
            false_positive = simulate(n, discordance, 0, args.simulate, rng)
            print(f'| {scenario} | {n} | {discordance:.0%} | {100 * gap:.2f} | {power:.2%} | {false_positive:.2%} |')
            label = f'{scenario} (n={n}, discordance={discordance:.0%}, gap={100 * gap:.2f} pp)'
            if power < MIN_SIMULATED_POWER:
                failures.append(f'{label}: power {power:.2%} is below {MIN_SIMULATED_POWER:.0%}.')
            if false_positive > false_positive_limit:
                failures.append(f'{label}: false-positive rate {false_positive:.2%} exceeds '
                                f'{false_positive_limit:.2%}.')
        if failures:
            parser.exit(1, 'Monte Carlo verification failed.\n' + '\n'.join(failures) + '\n')


if __name__ == '__main__':
    main()
