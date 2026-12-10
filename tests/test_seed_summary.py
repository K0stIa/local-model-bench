import io
import json
import random
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from bench.__main__ import _report
from bench.stats import pass_at_k, summarize_seeds


def row(task, seed, passed, status=None):
    result = dict(type='result', task=task, sampling_seed=seed, wall_s=1,
                  score=dict(functional_pass=passed, strict_pass=passed))
    if status is not None:
        result['score']['status'] = status
    return result


class SeedSummaryTests(unittest.TestCase):
    def test_per_seed_mean_sample_sd_range_and_repeat_weighting(self):
        rows = [row('a', 1, True), row('a', 1, False), row('b', 1, False),
                row('a', 2, True), row('b', 2, True)]
        summary = summarize_seeds(rows)
        self.assertEqual(summary['per_seed'], [
            dict(sampling_seed=1, pass_at_1=.25, n_tasks=2),
            dict(sampling_seed=2, pass_at_1=1., n_tasks=2),
        ])
        self.assertEqual(summary['mean'], .625)
        self.assertAlmostEqual(summary['seed_sd'], .75 / 2**.5)
        self.assertEqual(summary['seed_range'], (.25, 1.))

    def test_exclusions_functional_pass_and_unequal_seed_denominators(self):
        rows = [row('a', 1, True), row('b', 1, False, 'infra_error'),
                row('c', 1, False, 'timeout_cpu'), row('d', 1, False, 'timeout_wall'),
                row('a', 2, False, 'pass'), row('b', 2, False, 'oom')]
        summary = summarize_seeds(rows)
        self.assertEqual(summary['n_tasks'], 2)
        self.assertEqual([item['n_tasks'] for item in summary['per_seed']], [1, 2])
        self.assertEqual(summary['mean'], .5)
        self.assertEqual(summary['bootstrap_ci'], (0., .5))
        self.assertEqual(summary['bootstrap_draws_used'], 2000)
        self.assertEqual(summary['bootstrap_draws_requested'], 2000)

    def test_complete_coverage_preserves_pre_change_bootstrap_exactly(self):
        rows = [row(str(i), seed, (i + seed) % 4 < seed)
                for i in range(9) for seed in (1, 2, 3)]
        self.assertEqual(summarize_seeds(rows, bootstrap_samples=31)['bootstrap_ci'],
                         (0.21296296296296294, 0.6944444444444444))

    def test_single_usable_draw_has_no_interval_and_reports_reason(self):
        from bench.stats import _task_bootstrap

        # Valid task unions cannot yield empty draws; inject an uncovered task
        # directly to exercise the defensive threshold.
        with patch('bench.stats.Random') as rng:
            rng.return_value.choices.side_effect = [[0, 0]] + [[1, 1]] * 5
            self.assertEqual(_task_bootstrap({1: {'a': 1.}}, ['a', 'b'], 6, 0), (None, 1))
        rows = [row('a', 1, True)]
        with patch('bench.stats._task_bootstrap', return_value=(None, 1)):
            summary = summarize_seeds(rows, bootstrap_samples=6)
            self.assertIsNone(summary['bootstrap_ci'])
            self.assertEqual(summary['bootstrap_ci_unavailable_reason'], 'insufficient usable draws')
            self.assertEqual(summary['bootstrap_draws_used'], 1)
            self.assertEqual(summary['bootstrap_draws_requested'], 6)

    def test_unknown_seed_and_malformed_manifest_attempts_in_report(self):
        self.assertIsNone(json.loads(self.report([row('a', None, True)]))
                          ['seed_summary']['per_seed'][0]['sampling_seed'])
        manifest = dict(type='manifest', sampling_seeds=[7, 8], attempts=[
            None, {}, {'task': 'a'}, {'seed': 7}, {'task': 'a', 'seed': True},
            {'task': 'a', 'seed': 8, 'repeat': -1}, {'task': 'a', 'seed': 7},
        ])
        rows = [manifest, row('a', None, True), row('b', None, False)]
        summary = json.loads(self.report(rows))['seed_summary']
        self.assertEqual([entry['sampling_seed'] for entry in summary['per_seed']], [7, None])
        self.assertIn('Seed unknown', self.report(rows, 'markdown'))

    def test_single_legacy_seed_and_empty_or_all_excluded(self):
        summary = summarize_seeds([dict(type='manifest', profile={'seed': 42}), row('a', None, True)])
        self.assertEqual(summary['n_seeds'], 1)
        self.assertEqual(summary['per_seed'][0]['sampling_seed'], 42)
        self.assertEqual(summary['bootstrap_ci'], (1., 1.))
        self.assertIsNone(summary['seed_sd'])
        self.assertIsNone(summary['seed_range'])
        for rows in ([], [row('a', 1, False, 'infra_error')]):
            summary = summarize_seeds(rows)
            self.assertEqual((summary['n_tasks'], summary['n_seeds']), (0, 0))
            self.assertEqual(summary['per_seed'], [])
            self.assertIsNone(summary['mean'])
            self.assertIsNone(summary['bootstrap_ci'])

    def test_bootstrap_seed_determinism_and_perfect_clustering(self):
        one = [row(str(i), 1, i < 8) for i in range(20)]
        many = one + [dict(item, sampling_seed=seed) for seed in range(2, 6) for item in one]
        def interval(rows, seed):
            return summarize_seeds(rows, bootstrap_samples=31, seed=seed)['bootstrap_ci']

        ci = interval(one, 0)
        self.assertEqual(ci, interval(list(reversed(one)), 0))
        self.assertNotEqual(ci, interval(one, 1))
        self.assertEqual(ci, interval(many, 0))
        naive = [dict(item, task=f'{item["task"]}:{item["sampling_seed"]}', sampling_seed=1)
                 for item in many]
        naive_lo, naive_hi = interval(naive, 0)
        self.assertGreater(ci[1] - ci[0], naive_hi - naive_lo)

    def test_synthetic_known_mean_and_bootstrap_coverage(self):
        rng = random.Random(200)
        covered = 0
        estimates = []
        trials = 200
        for trial in range(trials):
            rows = []
            for task in range(80):
                difficulty = rng.choice((.2, .8))
                for seed, shift in enumerate((-.1, 0, .1)):
                    rows.append(row(str(task), seed, rng.random() < difficulty + shift))
            summary = summarize_seeds(rows, bootstrap_samples=300, seed=trial)
            estimates.append(summary['mean'])
            lo, hi = summary['bootstrap_ci']
            covered += lo <= .5 <= hi
        self.assertAlmostEqual(sum(estimates) / trials, .5, delta=.015)
        self.assertTrue(.88 <= covered / trials <= .99, covered / trials)

    def test_pass_at_k_identities_and_per_task_average(self):
        self.assertAlmostEqual(pass_at_k({'a': (5, 2)}, 1), 2 / 5)
        self.assertEqual(pass_at_k({'a': (3, 3)}, 3), 1.)
        self.assertEqual(pass_at_k({'a': (3, 0)}, 3), 0.)
        self.assertAlmostEqual(pass_at_k({'a': (5, 2), 'b': (2, 0)}, 2), .35)
        self.assertIsNone(pass_at_k({'a': (1, 1)}, 2))
        self.assertIsNone(pass_at_k({}, 1))
        self.assertAlmostEqual(pass_at_k({'a': (10**16, 1)}, 2), 2e-16, delta=1e-30)

    def test_pass_at_k_rejects_negative_k_impossible_counts_and_bools(self):
        for counts, k in [({'a': (1, 0)}, -1), ({'a': (1, 2)}, 1),
                          ({'a': (True, 0)}, 1), ({'a': (1, False)}, 1),
                          ({'a': (1, 0)}, True)]:
            with self.subTest(counts=counts, k=k), self.assertRaises(ValueError):
                pass_at_k(counts, k)

    @staticmethod
    def report(rows, output_format='json'):
        path = Mock()
        path.read_text.return_value = '\n'.join(map(json.dumps, rows))
        with redirect_stdout(io.StringIO()) as output:
            _report(path, output_format)
        return output.getvalue()

    def test_report_additive_json_matches_full_origin_main_golden(self):
        rows = [row('a', 42, True), row('a', 43, False), row('b', 43, False, 'infra_error')]
        report = json.loads(self.report(rows))
        self.assertEqual(report.pop('seed_summary')['mean'], .5)
        self.assertIsNone(report['time'].pop('total_task_s_total'))
        self.assertIsNone(report['time'].pop('median_total_task_s'))
        self.assertEqual(report['time'].pop('attempts_with_total_task'), 0)
        golden = Path(__file__).with_name('fixtures') / 'bench_report_origin_main.json'
        self.assertEqual(report, json.loads(golden.read_text()))

    def test_markdown_functional_method_counts_and_unavailable_ci(self):
        rows = [row('a', 42, True), row('a', 43, False)]
        rendered = self.report(rows, 'markdown')
        for text in ('Mean functional pass@1', '95% task-bootstrap CI', '0.5000 [0.5000; 0.5000]',
                     'Seed 42', 'Seed 43', 'Model noise', '1 retained tasks', '2000/2000 usable draws',
                     'Method: 95% task-cluster percentile bootstrap'):
            self.assertIn(text, rendered)
        self.assertIn('CI unavailable: no retained tasks', self.report([], 'markdown'))

    def test_default_report_bootstrap_is_deterministic(self):
        rows = [row('a', 7, True), row('a', 8, True), row('b', 8, False)]
        first, second = (json.loads(self.report(rows))['seed_summary'] for _ in range(2))
        self.assertEqual(first['bootstrap_ci'], [0., 1.])
        self.assertEqual(first['bootstrap_ci'], second['bootstrap_ci'])
