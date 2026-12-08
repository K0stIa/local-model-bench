import json
from itertools import combinations
from math import comb
from pathlib import Path
from random import Random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


class ExactTests(unittest.TestCase):
    def test_mcnemar_matches_scipy_and_statsmodels_exact_reference_values(self):
        from bench.stats import mcnemar

        # scipy.stats.binomtest(k, n, p=0.5) and statsmodels' exact McNemar
        # use 2 * Binomial(n, 0.5).cdf(min(b, c)), capped at 1.
        for b, c, expected in [(0, 0, 1), (4, 4, 1), (4, 5, 1),
                               (0, 6, 0.03125), (1, 7, 0.0703125),
                               (3, 14, 0.012725830078125), (10, 20, 0.09873714670538902)]:
            with self.subTest(b=b, c=c):
                self.assertEqual(mcnemar(b, c), expected)
                self.assertEqual(mcnemar(c, b), expected)

    def test_agresti_approval_surveys_literature_example(self):
        from bench.stats import mcnemar

        # Agresti, Categorical Data Analysis (1990), p. 350, also used in R's
        # mcnemar.test docs. The paired table is [[794, 150], [86, 570]].
        # Reference p uses the exact doubled lower tail for 86 out of 236.
        self.assertAlmostEqual(mcnemar(150, 86), 3.715936139571442e-05, delta=1e-18)

    def test_exact_binomial_matches_brute_force_sums(self):
        from bench.stats import exact_binomial_test

        for n in [*range(25), 100, 1500]:
            masses = [comb(n, i) for i in range(n + 1)]
            for k in range(n + 1) if n < 25 else (0, n // 4, n // 2 - 1, n // 2, n):
                expected = min(1, 2 * min(sum(masses[:k + 1]), sum(masses[k:])) / (2**n))
                self.assertEqual(exact_binomial_test(k, n), expected, (k, n))

    def test_invalid_counts_and_pvalues_are_rejected(self):
        from bench.stats import exact_binomial_test, holm, mcnemar

        for k, n in [(-1, 2), (3, 2), (0, -1), (0.5, 2)]:
            with self.subTest(k=k, n=n), self.assertRaises(ValueError):
                exact_binomial_test(k, n)
        with self.assertRaises(ValueError):
            mcnemar(-1, 2)
        for p in (-0.1, 1.1, float('nan'), float('inf')):
            with self.subTest(p=p), self.assertRaises(ValueError):
                holm([0.5, p])

    def test_holm_restores_input_order_and_applies_running_max_and_cap(self):
        from bench.stats import holm

        self.assertEqual(holm([]), [])
        self.assertEqual(holm([0.2]), [0.2])
        self.assertEqual(holm([0.7, 0.025, 0.02, 0.6, 0.025]), [1, 0.1, 0.1, 1, 0.1])

    def test_seeded_null_simulation_false_positive_rate_at_most_five_percent(self):
        from bench.stats import mcnemar

        rng = Random(297)
        trials = 5000
        for discordance in (0.1, 0.2, 0.3):
            rejected = 0
            for _ in range(trials):
                discordant = rng.binomialvariate(164, discordance)
                wins = rng.binomialvariate(discordant, 0.5)
                rejected += mcnemar(wins, discordant - wins) < 0.05
            self.assertLessEqual(rejected / trials, 0.05, discordance)

    def test_seeded_six_model_null_simulation_holm_controls_familywise_error(self):
        from bench.stats import holm, mcnemar

        rng = Random(297)
        trials = 2000
        rejected = 0
        for _ in range(trials):
            models = [rng.getrandbits(100) for _ in range(6)]
            pvalues = [mcnemar((a & ~b).bit_count(), (b & ~a).bit_count())
                       for a, b in combinations(models, 2)]
            rejected += min(holm(pvalues)) < 0.05
        self.assertLessEqual(rejected / trials, 0.05)


def result(task, status, seed=42, repeat=0):
    return {'type': 'result', 'task': task, 'sampling_seed': seed, 'repeat': repeat,
            'score': {'status': status}}


class CompareTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def write_run(self, name, rows):
        path = self.directory / f'{name}.jsonl'
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
        return path

    def compare(self, *paths, output_json=True):
        cmd = [sys.executable, '-B', '-m', 'bench', 'compare', *map(str, paths)]
        if output_json:
            cmd.append('--json')
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10)

    def load_comparison(self, *paths):
        proc = self.compare(*paths)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return json.loads(proc.stdout)

    def test_two_file_cli_prints_counts_p_delta_and_verdict_in_both_directions(self):
        a = self.write_run('A', [result(str(i), 'pass') for i in range(7)])
        b = self.write_run('B', [result(str(i), 'wrong_answer') for i in range(6)]
                           + [result('6', 'pass')])
        proc = self.compare(a, b, output_json=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for field in ['b=6', 'c=0', 'p=0.03125', 'Δ=+85.71 pp', 'retained=7', 'dropped=0',
                      'significant']:
            self.assertIn(field, proc.stdout)
        forward, = self.load_comparison(a, b)
        reverse, = self.load_comparison(b, a)
        self.assertEqual((reverse['b'], reverse['c']), (0, 6))
        self.assertEqual(reverse['delta_pp'], -forward['delta_pp'])
        self.assertEqual(reverse['p_holm'], forward['p'])
        self.assertEqual(reverse['verdict'], 'significant')

    def test_six_files_compare_all_fifteen_pairs_with_holm_including_unevaluable(self):
        tasks = [str(i) for i in range(9)]
        paths = [self.write_run('A', [result(task, 'pass' if i != 8 else 'wrong_answer')
                                     for i, task in enumerate(tasks)]),
                 self.write_run('B', [result(task, 'wrong_answer') for task in tasks])]
        for name in 'CDEF':
            paths.append(self.write_run(name, [result(task, 'infra_error') for task in tasks]))
        rows = self.load_comparison(*paths)
        self.assertEqual([(r['file_a'], r['file_b']) for r in rows],
                         list(combinations(map(str, paths), 2)))
        self.assertEqual(rows[0]['p'], 0.0078125)
        self.assertEqual(rows[0]['p_holm'], 15 * 0.0078125)
        self.assertEqual(rows[0]['verdict'], 'not established')
        for row in rows[1:]:
            self.assertEqual((row['p'], row['p_holm'], row['delta_pp']), (1, 1, None))
            self.assertEqual((row['retained'], row['dropped'], row['verdict']),
                             (0, 9, 'not established'))
        proc = self.compare(*paths, output_json=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn('not established (unevaluable, underpowered / incomplete)', proc.stdout)

    def test_score_statuses_override_legacy_fields_and_only_infrastructure_drops(self):
        statuses = ['pass', 'wrong_answer', 'runtime_error', 'format_error', 'timeout_cpu',
                    'timeout_wall', 'oom', 'truncated', 'unknown', 'infra_error']
        left = [result(status, status) for status in statuses]
        for row in left:
            row['score']['functional_pass'] = row['task'] != 'pass'
        left[0]['error'] = 'status is authoritative'
        right = [result(status, 'pass') for status in reversed(statuses)]
        a = self.write_run('A', left)
        b = self.write_run('B', right)
        row, = self.load_comparison(a, b)
        self.assertEqual((row['b'], row['c'], row['retained'], row['dropped']), (0, 8, 9, 1))
        self.assertTrue(row['incomplete'])

    def test_legacy_seed_repeat_pass_and_error_fallbacks(self):
        a = self.write_run('A', [
            {'type': 'manifest', 'seed': 99, 'profile': {'seed': 7},
             'task_ids': ['x', 'y', 'z', 'w']},
            {'type': 'result', 'task': 'y', 'request': {'seed': 7},
             'score': {'functional_pass': False}},
            {'type': 'result', 'task': 'x', 'score': {'functional_pass': True}},
            {'type': 'result', 'task': 'z', 'error': 'transport', 'score': {'functional_pass': True}},
            {'type': 'result', 'task': 'w', 'request': {'seed': 7},
             'score': {'functional_pass': True}},
            {'type': 'stop'},
        ])
        b = self.write_run('B', [result('w', 'wrong_answer', 7), result('x', 'wrong_answer', 7),
                                 result('y', 'pass', 7), result('z', 'pass', 7)])
        row, = self.load_comparison(a, b)
        self.assertEqual(row['sampling_seed'], 7)
        self.assertEqual((row['b'], row['c'], row['retained'], row['dropped']), (2, 1, 3, 1))

    def test_manifest_attempt_with_missing_result_is_fail_and_unmatched_task_is_dropped(self):
        a = self.write_run('A', [
            {'type': 'manifest', 'attempts': [{'task': 'x', 'seed': 4, 'repeat': 0},
                                             {'task': 'y', 'seed': 4, 'repeat': 0}]},
            result('y', 'pass', 4),
        ])
        b = self.write_run('B', [result('x', 'pass', 4), result('z', 'pass', 4)])
        row, = self.load_comparison(a, b)
        self.assertEqual((row['b'], row['c'], row['retained'], row['dropped']), (0, 1, 1, 2))
        self.assertEqual(row['delta_pp'], -100)

    def test_missing_results_after_recorded_run_stop_are_excluded(self):
        tasks = [str(i) for i in range(10)]
        a = self.write_run('A', [result(task, 'pass') for task in tasks])
        cases = [('error_requires_inspection', [result('1', 'infra_error')]), ('time_budget', [])]
        for reason, extra_results in cases:
            with self.subTest(reason=reason):
                b = self.write_run('B', [{'type': 'manifest', 'task_ids': tasks},
                                         result('0', 'pass'), *extra_results,
                                         {'type': 'stop', 'reason': reason}])
                row, = self.load_comparison(a, b)
                self.assertEqual((row['retained'], row['dropped']), (1, 9))
                self.assertEqual((row['b'], row['c'], row['p'], row['verdict']),
                                 (0, 0, 1, 'not established'))

    def test_legacy_request_seed_can_identify_planned_tasks_without_manifest_seed(self):
        a = self.write_run('A', [
            {'type': 'manifest', 'seed': 99, 'task_ids': ['x', 'y']},
            {'type': 'result', 'task': 'x', 'request': {'seed': 5},
             'score': {'functional_pass': True}},
        ])
        b = self.write_run('B', [result('x', 'pass', 5), result('y', 'pass', 5)])
        row, = self.load_comparison(a, b)
        self.assertEqual(row['sampling_seed'], 5)
        self.assertEqual((row['b'], row['c'], row['retained'], row['dropped']), (0, 1, 2, 0))

    def test_seedless_row_uses_unambiguous_manifest_attempt_and_rejects_ambiguity(self):
        planned = {'type': 'manifest', 'attempts': [{'task': 'x', 'seed': 7, 'repeat': 0}]}
        legacy = {'type': 'result', 'task': 'x', 'score': {'functional_pass': True}}
        a = self.write_run('A', [planned, legacy])
        b = self.write_run('B', [result('x', 'pass', 7)])
        row, = self.load_comparison(a, b)
        self.assertEqual((row['sampling_seed'], row['b'], row['c'], row['retained']), (7, 0, 0, 1))

        planned['attempts'].append({'task': 'x', 'seed': 8, 'repeat': 0})
        proc = self.compare(self.write_run('A', [planned, legacy]), b)
        self.assertEqual(proc.returncode, 2)
        self.assertIn('missing its sampling seed', proc.stderr)

    def test_legacy_rows_without_seed_metadata_match_the_harness_default(self):
        a = self.write_run('A', [{'type': 'result', 'task': 'x',
                                  'score': {'functional_pass': True}}])
        b = self.write_run('B', [result('x', 'wrong_answer')])
        row, = self.load_comparison(a, b)
        self.assertEqual((row['sampling_seed'], row['b'], row['retained']), (42, 1, 1))

    def test_exactly_five_percent_dropped_is_not_flagged_incomplete(self):
        rows = [result(str(i), 'pass') for i in range(20)]
        a = self.write_run('A', rows)
        b = self.write_run('B', rows[:-1])
        row, = self.load_comparison(a, b)
        self.assertEqual((row['retained'], row['dropped']), (19, 1))
        self.assertFalse(row['incomplete'])

    def test_multiseed_keeps_one_observation_per_task_and_reports_majority_and_mean(self):
        left = [result('x', 'pass', 1), result('x', 'pass', 2),
                result('y', 'pass', 1), result('y', 'wrong_answer', 2),
                result('z', 'pass', 1), result('z', 'infra_error', 2)]
        right = [result('x', 'pass', 1), result('x', 'wrong_answer', 2),
                 result('y', 'wrong_answer', 1), result('y', 'wrong_answer', 2),
                 result('z', 'pass', 1), result('z', 'pass', 2)]
        a = self.write_run('A', left)
        b = self.write_run('B', right[::-1])
        rows = self.load_comparison(a, b)
        by_analysis = {(r['analysis'], r['sampling_seed']): r for r in rows}
        expected = {('majority', None): (1, 0, 50), ('mean', None): (1, 0, 50),
                    ('seed', 1): (1, 0, 50), ('seed', 2): (1, 0, 50)}
        self.assertEqual(by_analysis.keys(), expected.keys())
        for key, outcomes in expected.items():
            row = by_analysis[key]
            self.assertEqual((row['b'], row['c'], row['delta_pp']), outcomes)
            self.assertEqual((row['retained'], row['dropped'], row['p']), (2, 1, 1))

    def test_repeat_and_sampling_seed_keys_do_not_pair_unmatched_attempts(self):
        a = self.write_run('A', [result('x', 'wrong_answer', 1, 0), result('x', 'pass', 1, 1),
                                 result('x', 'pass', 2, 0), result('y', 'pass', 1, 0)])
        b = self.write_run('B', [result('x', 'pass', 1, 1), result('x', 'pass', 1, 2),
                                 result('x', 'wrong_answer', 2, 0), result('y', 'pass', 2, 0)])
        majority, mean, seed1, seed2 = self.load_comparison(a, b)
        self.assertEqual((majority['b'], majority['c'], majority['delta_pp']), (1, 0, 100))
        self.assertEqual((mean['b'], mean['c'], mean['delta_pp']), (1, 0, 50))
        self.assertEqual((seed1['b'], seed1['c'], seed1['delta_pp']), (0, 0, 0))
        self.assertEqual((seed2['b'], seed2['c'], seed2['delta_pp']), (1, 0, 100))
        self.assertTrue(all((r['retained'], r['dropped']) == (1, 1)
                            for r in (majority, mean, seed1, seed2)))

    def test_mean_delta_labels_the_majority_test_when_their_directions_disagree(self):
        a = self.write_run('A', [result(str(i), 'pass' if i < 6 and seed <= 3 else 'wrong_answer', seed)
                                 for seed in range(1, 5) for i in range(10)])
        b = self.write_run('B', [result(str(i), 'pass' if seed <= 2 else 'wrong_answer', seed)
                                 for seed in range(1, 5) for i in range(10)])
        majority, mean, *_ = self.load_comparison(a, b)
        self.assertEqual((majority['delta_pp'], mean['delta_pp']), (60, -5))
        self.assertEqual((mean['test_basis'], mean['p_holm'], mean['verdict']),
                         ('task_majority', 0.03125, 'significant'))
        proc = self.compare(a, b, output_json=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn('[mean Δ, majority test] b=6 c=0', proc.stdout)

    def test_holm_family_size_is_per_seed_and_aggregate_method(self):
        left = [result(str(i), 'pass', seed) for seed in (1, 2) for i in range(8)]
        right = [result(str(i), 'wrong_answer', seed) for seed in (1, 2) for i in range(8)]
        a, b, c = self.write_run('A', left), self.write_run('B', right), self.write_run('C', right[:8])
        rows = self.load_comparison(a, b, c)
        self.assertEqual(len(rows), 12)
        for row in rows:
            if row['file_b'] == str(b):
                self.assertEqual((row['p'], row['p_holm']), (0.0078125, 0.0234375))
                self.assertEqual(row['verdict'], 'significant')
            if row['file_b'] == str(c) and row['sampling_seed'] == 2:
                self.assertEqual((row['p'], row['p_holm'], row['retained']), (1, 1, 0))

    def test_duplicate_attempt_keys_are_rejected_and_single_file_is_a_usage_error(self):
        a = self.write_run('A', [result('x', 'infra_error'), result('x', 'pass')])
        b = self.write_run('B', [result('x', 'pass')])
        for paths, message in [((a, b), 'duplicate attempt'), ((b,), 'at least two')]:
            proc = self.compare(*paths)
            self.assertEqual(proc.returncode, 2)
            self.assertIn(message, proc.stderr)

    def test_compare_rejects_different_declared_suites_and_malformed_jsonl(self):
        a = self.write_run('A', [{'type': 'manifest', 'suite': 'bfcl'}, result('x', 'pass')])
        b = self.write_run('B', [{'type': 'manifest', 'suite': 'assist-mini'}, result('x', 'pass')])
        proc = self.compare(a, b)
        self.assertEqual(proc.returncode, 2)
        self.assertIn('same suite', proc.stderr)
        b.write_text('\n{invalid JSON}\n', encoding='utf-8')
        proc = self.compare(a, b)
        self.assertEqual(proc.returncode, 2)
        self.assertIn(f'{b}:2:', proc.stderr)
