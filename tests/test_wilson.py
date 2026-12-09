from decimal import Decimal, localcontext
import math
import random
import unittest

from bench import stats


# Standard normal 97.5th percentile used by the two-sided 95% score interval.
Z_95 = Decimal('1.959963984540054')


def reference_interval(k, n):
    """Evaluate the statsmodels Wilson formula in count space at 50 digits."""
    with localcontext() as context:
        context.prec = 50
        z_squared = Z_95 ** 2
        center = (Decimal(k) + z_squared / 2) / (n + z_squared)
        half = Z_95 * (Decimal(k) * (n - k) / n + z_squared / 4).sqrt() / (n + z_squared)
        return float(center - half) if k else 0.0, float(center + half) if k < n else 1.0


class WilsonIntervalTests(unittest.TestCase):
    def test_known_wilson_reference_values_and_exact_boundary_endpoints(self):
        # Wilson (1927), doi:10.1080/01621459.1927.10502953, score interval formula.
        # These are the two-sided 95% values used by statsmodels' Wilson method.
        for k, n, expected in (
            (8, 10, (0.490162471536642, 0.943317848545625)),
            (0, 10, (0.0, 0.277532799862889)),
            (10, 10, (0.722467200137111, 1.0)),
            (1, 2, (0.094531205734231, 0.905468794265769)),
            (1, 4, (0.045587260809701, 0.699358157417598)),
        ):
            with self.subTest(k=k, n=n):
                low, high = stats.wilson_interval(k, n)
                self.assertAlmostEqual(low, expected[0], delta=1e-12)
                self.assertAlmostEqual(high, expected[1], delta=1e-12)
                if k == 0:
                    self.assertEqual(low, 0.0)
                if k == n:
                    self.assertEqual(high, 1.0)

    def test_statsmodels_formula_decimal_grid_agrees_within_1e_9(self):
        for n in (*range(1, 201), 10**4, 10**9, 10**15):
            counts = range(n + 1) if n <= 200 else (0, 1, n // 10, n // 2, n - 1, n)
            for k in counts:
                actual = stats.wilson_interval(k, n)
                expected = reference_interval(k, n)
                self.assertAlmostEqual(actual[0], expected[0], delta=1e-9, msg=(k, n, 'low'))
                self.assertAlmostEqual(actual[1], expected[1], delta=1e-9, msg=(k, n, 'high'))

    def test_bounds_are_roots_and_match_brute_force_score_test_inversion(self):
        z_squared = float(Z_95 ** 2)
        steps = 10_000
        for k, n in ((0, 10), (1, 20), (8, 10), (50, 100), (10, 10)):
            def score_residual(p):
                return (k / n - p) ** 2 - z_squared * p * (1 - p) / n

            low, high = stats.wilson_interval(k, n)
            self.assertAlmostEqual(score_residual(low), 0, delta=1e-14)
            self.assertAlmostEqual(score_residual(high), 0, delta=1e-14)
            accepted = [p / steps for p in range(steps + 1) if score_residual(p / steps) <= 0]
            self.assertEqual((math.ceil(low * steps), math.floor(high * steps)),
                             (round(accepted[0] * steps), round(accepted[-1] * steps)))

    def test_symmetry_and_monotonicity_in_number_of_successes(self):
        for n in (1, 10, 20, 164):
            previous = (0.0, 0.0)
            for k in range(n + 1):
                low, high = stats.wilson_interval(k, n)
                complement_low, complement_high = stats.wilson_interval(n - k, n)
                self.assertAlmostEqual(low, 1 - complement_high, delta=1e-14)
                self.assertAlmostEqual(high, 1 - complement_low, delta=1e-14)
                self.assertGreaterEqual(low, previous[0])
                self.assertGreaterEqual(high, previous[1])
                self.assertTrue(0 <= low <= k / n <= high <= 1)
                previous = (low, high)

    def test_seeded_binomial_coverage_is_near_95_percent(self):
        rng = random.Random(296)
        trials, n = 4000, 100
        intervals = [stats.wilson_interval(k, n) for k in range(n + 1)]
        for p in (0.1, 0.5, 0.9):
            covered = 0
            for _ in range(trials):
                k = sum(rng.random() < p for _ in range(n))
                low, high = intervals[k]
                covered += low <= p <= high
            self.assertLessEqual(0.92, covered / trials, msg=p)
            self.assertLessEqual(covered / trials, 0.97, msg=p)

    def test_seeded_binomial_coverage_at_bfcl_category_size(self):
        rng = random.Random(296)
        n, trials = 20, 4000
        intervals = [stats.wilson_interval(k, n) for k in range(n + 1)]
        for p in (0.1, 0.5, 0.9):
            with self.subTest(p=p):
                covered = 0
                for _ in range(trials):
                    k = sum(rng.random() < p for _ in range(n))
                    low, high = intervals[k]
                    covered += low <= p <= high
                self.assertLessEqual(0.92, covered / trials)
                self.assertLessEqual(covered / trials, 0.97)

    def test_empty_sample_has_no_interval(self):
        self.assertIsNone(stats.wilson_interval(0, 0))

    def test_other_confidence_levels_change_the_width(self):
        low_90, high_90 = stats.wilson_interval(8, 10, confidence=0.90)
        low_99, high_99 = stats.wilson_interval(8, 10, confidence=0.99)
        self.assertTrue(low_99 < low_90 < 0.8 < high_90 < high_99)
        # The 90% normal critical value is 1.6448536269514722.
        for bound in (low_90, high_90):
            self.assertAlmostEqual((0.8 - bound) ** 2,
                                   1.6448536269514722 ** 2 * bound * (1 - bound) / 10,
                                   delta=1e-14)
        low, high = stats.wilson_interval(8, 10, confidence=math.nextafter(1, 0))
        self.assertTrue(0 < low < low_99 < high_99 < high < 1)

    def test_invalid_counts_and_confidence_raise_value_error(self):
        for k, n in ((-1, 10), (11, 10), (1, 0), (0, -1), (0, 2.0), (True, 2), (0, False)):
            with self.subTest(k=k, n=n), self.assertRaises(ValueError):
                stats.wilson_interval(k, n)
        for confidence in (0, 1, -0.1, 1.1, math.inf, math.nan, True, None, '0.95'):
            with self.subTest(confidence=confidence), self.assertRaises(ValueError):
                stats.wilson_interval(0, 0, confidence)


class AuditorAgreementTests(unittest.TestCase):
    def test_independent_auditor_matches_bench_stats_on_a_grid(self):
        from scripts import audit_independent

        for n in range(1, 301):
            for k in range(n + 1):
                low, high = stats.wilson_interval(k, n)
                audited = audit_independent.wilson_95(k, n)
                self.assertAlmostEqual(low, audited[0], delta=1e-12, msg=(k, n))
                self.assertAlmostEqual(high, audited[1], delta=1e-12, msg=(k, n))
