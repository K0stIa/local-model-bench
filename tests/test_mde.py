from contextlib import redirect_stderr, redirect_stdout
from fractions import Fraction
from io import StringIO
from itertools import cycle
from math import comb, fsum
from pathlib import Path
import random
import re
import subprocess
import sys
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import mde


SIMULATION_HEADING = '## Monte-Carlo verification (seed 289, 10,000 repeats)'


class McNemarPlanningTests(unittest.TestCase):
    def test_rejection_cutoff_matches_brute_force_binomial_tail(self):
        for d in range(201):
            with self.subTest(discordant=d):
                tail = Fraction(0)
                cutoff = -1
                for k in range(d + 1):
                    tail += Fraction(comb(d, k), 2 ** d)
                    p_value = min(1, 2 * tail)
                    if p_value < Fraction(1, 20):
                        cutoff = k
                self.assertEqual(mde._rejection_cutoff(d), cutoff)

    def test_binomial_pmf_normalizes_at_extreme_probabilities(self):
        for p in (1e-6, 1 - 1e-6):
            with self.subTest(p=p):
                self.assertAlmostEqual(fsum(mde._binomial_pmf(2000, p)), 1.0, places=14)

    def test_exact_two_sided_power_matches_binomial_reference(self):
        # The two-sided exact binomial test with five discordances cannot
        # reject at 5%. With six it rejects only for an all-one-side result.
        self.assertEqual(mde.exact_power(5, 1, 1), 0)
        self.assertAlmostEqual(mde.exact_power(6, 1, 0), 0.03125)
        # Connor's paired design: P(D=6) = 0.5**6, then P(B=0 or 6)
        # with B ~ Binomial(6, 0.75) is 0.75**6 + 0.25**6.
        self.assertAlmostEqual(mde.exact_power(6, 0.5, 0.25), 0.00278472900390625)

    def test_impossible_effect_and_no_discordances(self):
        self.assertEqual(mde.exact_power(100, 0, 0), 0)
        self.assertIsNone(mde.minimum_detectable_effect(32, 0.1))
        invalid_inputs = ((0, 0.2, 0.1), (100, 0.1, 0.2), (100, 1.1, 0.2), (100, 0.2, -0.1))
        for n, discordance, gap in invalid_inputs:
            with self.subTest(n=n, discordance=discordance, gap=gap):
                with self.assertRaises(ValueError):
                    mde.exact_power(n, discordance, gap)

    def test_mde_is_smallest_hundredth_of_a_point_with_80_percent_power(self):
        gap = mde.minimum_detectable_effect(164, 0.2)
        self.assertIsNotNone(gap)
        self.assertGreaterEqual(mde.exact_power(164, 0.2, gap), 0.8)
        self.assertLess(mde.exact_power(164, 0.2, gap - 0.0001), 0.8)

    def test_mde_can_equal_the_discordance_cap_between_grid_points(self):
        # With n=6, the cap gives power q**6. The grid point below q falls short.
        q = 0.963494
        self.assertEqual(mde.minimum_detectable_effect(6, q), q)

    def test_sample_size_is_first_to_reach_80_percent_for_five_and_ten_points(self):
        # Reference sizes from scanning n with direct binomial sums over D
        # and B given D, using the paired design from Connor (1987).
        examples = (
            (0.10, 0.05, 337), (0.10, 0.10, 78),
            (0.20, 0.05, 658), (0.20, 0.10, 168),
            (0.30, 0.05, 975), (0.30, 0.10, 249),
        )
        for discordance, gap, n in examples:
            with self.subTest(discordance=discordance, gap=gap):
                self.assertEqual(mde.minimum_sample_size(discordance, gap), n)
                self.assertGreaterEqual(mde.exact_power(n, discordance, gap), 0.8)
                self.assertLess(mde.exact_power(n - 1, discordance, gap), 0.8)
        with self.assertRaises(ValueError):
            mde.minimum_sample_size(0.1, 0)

    def test_sample_size_respects_inclusive_max_n(self):
        with self.assertRaisesRegex(ValueError, 'max_n=5'):
            mde.minimum_sample_size(1, 1, max_n=5)
        self.assertEqual(mde.minimum_sample_size(1, 1, max_n=6), 6)

    def test_seeded_simulation_confirms_power_and_null_false_positives(self):
        repeats = 2_000
        n = 164
        discordance = 0.2
        gap = mde.minimum_detectable_effect(n, discordance)
        power = mde.simulate(n, discordance, gap, repeats, random.Random(289))
        false_positives = mde.simulate(n, discordance, 0, repeats, random.Random(290))
        self.assertGreaterEqual(power, 0.75)
        self.assertLessEqual(false_positives, 0.05)
        self.assertAlmostEqual(power, mde.exact_power(n, discordance, gap), delta=0.025)
        self.assertAlmostEqual(false_positives, mde.exact_power(n, discordance, 0), delta=0.02)
        self.assertEqual(power, mde.simulate(n, discordance, gap, repeats, random.Random(289)))
        self.assertEqual(mde.simulate(n, 0, 0, 1, random.Random(289)), 0)


class MdeCliTests(unittest.TestCase):
    def run_script(self, *args):
        return subprocess.run(
            [sys.executable, '-B', 'scripts/mde.py', *args],
            cwd=ROOT, capture_output=True, text=True,
        )

    def test_cli_reproduces_documented_tables_for_all_suite_sizes_and_gaps(self):
        result = self.run_script()
        self.assertEqual(result.returncode, 0, result.stderr)
        output = result.stdout
        self.assertIn('alpha = 0.05', output)
        self.assertIn('80% power', output)
        self.assertIn('| Suite | n | 10% | 20% | 30% |', output)
        for suite, n in (('HumanEval+', 164), ('BFCL', 100), ('BFCL', 500),
                         ('assist-mini', 32), ('assist-mini', 150), ('assist-mini', 200)):
            self.assertIn(f'| {suite} | {n} |', output)
        self.assertIn('| assist-mini | 32 | unreachable |', output)
        self.assertIn('| Discordance | n for 5 pp | n for 10 pp |', output)
        for discordance in ('10%', '20%', '30%'):
            self.assertRegex(output, rf'\| {discordance} \| \d+ \| \d+ \|')

        doc = (ROOT / 'docs/STATISTICS.md').read_text(encoding='utf-8')
        planning_section = doc.split(SIMULATION_HEADING, 1)[0]
        self.assertEqual(re.findall(r'^\| .+ \|$', output, re.MULTILINE),
                         re.findall(r'^\| .+ \|$', planning_section, re.MULTILINE))

    def test_simulate_flag_prints_seeded_power_and_false_positive_rates(self):
        result = self.run_script('--simulate', '10000')
        self.assertEqual(result.returncode, 0, result.stderr)
        marker = 'Monte Carlo with 10000 repeats per hypothesis (seed 289).'
        self.assertIn(marker, result.stdout)
        simulation_output = result.stdout.split(marker, 1)[1]
        self.assertIn('| Scenario | n | Discordance | Gap (pp) | Power | False positive |', simulation_output)
        rows = re.findall(r'^\| (?:HumanEval\+|BFCL|assist-mini|5 pp target|10 pp target) \|.*?'
                          r'\| \d+\.\d+% \| \d+\.\d+% \|$', simulation_output, re.MULTILINE)
        # At n=32, the 10% and 20% scenarios cannot reach 80% power.
        self.assertEqual(len(rows), 22)

    def test_simulate_flag_exits_nonzero_on_threshold_violation(self):
        for power, false_positive, message in (
            (0.74, 0.05, 'power 74.00% is below 75%'),
            (0.75, 0.06, 'false-positive rate 6.00% exceeds 5.65%'),
        ):
            with self.subTest(power=power, false_positive=false_positive):
                stderr = StringIO()
                with (
                    patch.object(sys, 'argv', ['mde.py', '--simulate', '10000']),
                    patch.object(mde, 'simulate', side_effect=cycle((power, false_positive))),
                    redirect_stdout(StringIO()),
                    redirect_stderr(stderr),
                    self.assertRaises(SystemExit) as exit_context,
                ):
                    mde.main()
                self.assertNotEqual(exit_context.exception.code, 0)
                self.assertIn(message, stderr.getvalue())
                self.assertIn('HumanEval+', stderr.getvalue())

    def test_simulate_flag_rejects_nonpositive_counts(self):
        for count in ('0', '-1'):
            with self.subTest(count=count):
                run = self.run_script('--simulate', count)
                self.assertEqual(run.returncode, 2)
                self.assertIn('must be positive', run.stderr)


class StatisticsProtocolTests(unittest.TestCase):
    def test_readme_fair_comparisons_links_to_statistics_protocol(self):
        readme = (ROOT / 'README.md').read_text(encoding='utf-8')
        fair_comparisons = readme.split('## Fair comparisons\n', 1)[1].split('\n## ', 1)[0]
        self.assertIn('](docs/STATISTICS.md)', fair_comparisons)
        self.assertTrue((ROOT / 'docs/STATISTICS.md').is_file())

    def test_adopted_protocol_documents_claim_gate_and_outcome_statuses(self):
        doc = (ROOT / 'docs/STATISTICS.md').read_text(encoding='utf-8')
        prose = ' '.join(doc.lower().split())
        for requirement in (
            'kostia can change', 'exact two-sided mcnemar', 'holm', '15 pairs',
            'adjusted p < 0.05', 'at least three seeds', 'non-overlapping',
            '95% student t interval', 'seed variance not observed',
            'difference not established', 'wor-292', '`timeout_cpu`',
            '`timeout_wall`', '`oom`', '`truncated`', '`infra_error`',
            'sensitivity analysis', 'underpowered / incomplete', 'report the counts',
        ):
            with self.subTest(requirement=requirement):
                self.assertIn(requirement, prose)
