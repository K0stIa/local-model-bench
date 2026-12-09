import importlib.util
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

        # Hand-written closed-form values: 2 * Binomial(n, 0.5).cdf(min(b, c)) capped at 1
        # (0/6 -> 2/64, 1/7 -> 2*9/256, ...). Library output is in the next test.
        for b, c, expected in [(0, 0, 1), (4, 4, 1), (4, 5, 1),
                               (0, 6, 0.03125), (1, 7, 0.0703125),
                               (3, 14, 0.012725830078125), (10, 20, 0.09873714670538902)]:
            with self.subTest(b=b, c=c):
                self.assertEqual(mcnemar(b, c), expected)
                self.assertEqual(mcnemar(c, b), expected)

    def test_matches_statsmodels_exact_mcnemar_fixture(self):
        from bench.stats import mcnemar

        # Regenerate with tests/fixtures/generate_mcnemar_reference.py. Generated with statsmodels 0.15.0 mcnemar(table, exact=True) and checked equal to
        # scipy 1.18.1 binomtest(min(b, c), b + c, 0.5); these are library output, not our formula.
        for b, c, expected in (
            (0, 0, 1.0), (0, 1, 1.0), (1, 0, 1.0), (3, 14, 0.012725830078125), (5, 5, 1.0),
            (0, 12, 0.00048828125), (2, 9, 0.0654296875), (10, 25, 0.016673847800120715),
            (17, 30, 0.07894069368148846), (40, 41, 1.0), (100, 160, 0.00023894190306813953),
            (0, 40, 1.8189894035458565e-12), (7, 8, 1.0),
        ):
            with self.subTest(b=b, c=c):
                self.assertAlmostEqual(mcnemar(b, c), expected, delta=max(1e-15, expected * 1e-9))
                self.assertEqual(mcnemar(b, c), mcnemar(c, b))

    @unittest.skipUnless(importlib.util.find_spec('scipy'), 'scipy is not installed')
    def test_matches_scipy_binomtest_on_a_grid_when_scipy_is_available(self):
        from scipy.stats import binomtest
        from bench.stats import exact_binomial_test

        self.assertEqual(exact_binomial_test(0, 0), 1.0)
        for n in range(1, 60):
            for k in range(n + 1):
                self.assertAlmostEqual(exact_binomial_test(k, n), binomtest(k, n, 0.5).pvalue,
                                       delta=1e-12, msg=(k, n))

    def test_agresti_approval_surveys_literature_example(self):
        from bench.stats import mcnemar

        # Agresti, Categorical Data Analysis (1990), p. 350, also in R's
        # mcnemar.test documentation: approval ratings before and after a speech,
        # paired table [[794, 150], [86, 570]]. The published asymptotic statistic
        # is z^2 = (86 - 150)^2 / (86 + 150) = 17.36 (p = 3.1e-5), so the example's
        # published conclusion is strong evidence of a change. The exact test must
        # agree in direction and order of magnitude; its own value is
        # 2 * P(Binomial(236, 0.5) <= 86), recomputed here by brute force.
        self.assertAlmostEqual((86 - 150) ** 2 / (86 + 150), 17.36, places=2)
        exact = min(1, 2 * sum(comb(236, i) for i in range(87)) / 2 ** 236)
        self.assertEqual(mcnemar(150, 86), exact)
        self.assertLess(mcnemar(150, 86), 1e-4)
        self.assertGreater(mcnemar(150, 86), 1e-5)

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
            self.assertGreater(rejected, 0, discordance)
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
        self.assertGreater(rejected, 0)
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

    def test_three_file_cli_holm_applies_running_max_in_pair_order(self):
        shared_ab = [f'ab{i}' for i in range(8)]
        shared_ac = [f'ac{i}' for i in range(5)]
        a = self.write_run('A', [result(task, 'pass') for task in shared_ab[:-1] + shared_ac]
                           + [result(shared_ab[-1], 'wrong_answer')])
        b = self.write_run('B', [result(task, 'wrong_answer') for task in shared_ab[:-1]]
                           + [result(shared_ab[-1], 'pass'), result('bc', 'pass')])
        c = self.write_run('C', [result(task, 'wrong_answer') for task in shared_ac]
                           + [result('bc', 'pass')])
        rows = self.load_comparison(a, b, c)
        self.assertEqual([(row['p'], row['p_holm']) for row in rows],
                         [(0.0703125, 0.1875), (0.0625, 0.1875), (1, 1)])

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
        self.assertIn('Holm family size is 15 (implicit', proc.stderr)
        self.assertTrue(all((row['family_size'], row['family_size_source']) == (15, 'implicit')
                            for row in rows))

    def test_explicit_matching_family_size_uses_holm(self):
        a = self.write_run('A', [result(str(i), 'pass') for i in range(8)])
        b = self.write_run('B', [result(str(i), 'wrong_answer') for i in range(8)])
        c = self.write_run('C', [result(str(i), 'infra_error') for i in range(8)])
        proc = self.compare(a, b, c, '--family-size', 3)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        rows = json.loads(proc.stdout)
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]['p_holm'], 3 * 0.0078125)
        self.assertTrue(all((row['family_size'], row['family_size_source']) == (3, 'explicit')
                            for row in rows))

    def test_explicit_mismatched_family_size_exits_with_usage_error(self):
        a = self.write_run('A', [result('task', 'pass')])
        b = self.write_run('B', [result('task', 'pass')])
        proc = self.compare(a, b, '--family-size', 3)
        self.assertEqual(proc.returncode, 2)
        self.assertEqual(proc.stdout, '')
        self.assertIn('--family-size 3 does not match the unordered pair count of 1 from 2 input files',
                      proc.stderr)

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

    def test_infrastructure_stop_excludes_missing_attempts_while_budget_and_unknown_stop_fail_them(self):
        tasks = [str(i) for i in range(10)]
        a = self.write_run('A', [result(task, 'pass') for task in tasks])
        cases = [('error_requires_inspection', (1, 9, 0)), ('time_budget', (9, 1, 8)),
                 ('unknown_reason', (9, 1, 8))]
        for reason, expected in cases:
            with self.subTest(reason=reason):
                b = self.write_run('B', [{'type': 'manifest', 'task_ids': tasks},
                                         result('0', 'pass'), result('1', 'infra_error'),
                                         {'type': 'stop', 'reason': reason}])
                proc = self.compare(a, b)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                row, = json.loads(proc.stdout)
                self.assertEqual((row['retained'], row['dropped'], row['b']), expected)
                self.assertTrue(row['incomplete'])
                self.assertEqual(row['time_budget_failures']['b'], 8 if reason == 'time_budget' else 0)
                self.assertEqual('8 attempts interrupted or left unrun by time_budget; scored FAIL'
                                 in proc.stderr, reason == 'time_budget')
                self.assertNotIn('no recorded stop', proc.stderr)
                self.assertEqual("unrecognized stop reason(s) 'unknown_reason'; 8 unrun attempts scored FAIL"
                                 in proc.stderr, reason == 'unknown_reason')

    def test_time_budget_stop_preserves_tasks_with_unmatched_unrun_attempts(self):
        manifest = {'type': 'manifest', 'task_ids': ['x', 'y'], 'sampling_seeds': [42, 7]}
        a = self.write_run('A', [manifest, result('x', 'pass'), result('y', 'pass'),
                                 {'type': 'stop', 'reason': 'time_budget'}])
        b = self.write_run('B', [result('x', 'wrong_answer'), result('y', 'pass')])
        rows = self.load_comparison(a, b)
        row, = (row for row in rows if row['sampling_seed'] == 42)
        self.assertEqual((row['b'], row['c'], row['retained'], row['dropped']), (1, 0, 2, 0))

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
        b = self.write_run('B', [result('x', 'wrong_answer', seed=42), result('x', 'pass', seed=7)])
        rows = self.load_comparison(a, b)
        row, = (row for row in rows if row['sampling_seed'] == 42)
        self.assertEqual((row['sampling_seed'], row['b'], row['c'], row['retained'], row['dropped']),
                         (42, 1, 0, 1, 0))
        self.assertEqual(row['role'], 'claim')

    def test_infrastructure_on_unmatched_seed_or_repeat_drops_task_in_either_file(self):
        a = self.write_run('A', [result(task, 'pass') for task in ('x', 'y', 'z')]
                           + [result('x', 'infra_error', seed=7)])
        b = self.write_run('B', [result(task, 'wrong_answer') for task in ('x', 'y', 'z')]
                           + [result('y', 'infra_error', repeat=1)])
        rows = self.load_comparison(a, b)
        row, = (row for row in rows if row['sampling_seed'] == 42)
        self.assertEqual((row['sampling_seed'], row['b'], row['c'], row['retained'], row['dropped']),
                         (42, 1, 0, 1, 2))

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
        expected = {('majority', None): (1, 0, 50), ('seed', 1): (1, 0, 50), ('seed', 2): (1, 0, 50)}
        self.assertEqual(by_analysis.keys(), expected.keys() | {('mean', None)})
        for key, outcomes in expected.items():
            row = by_analysis[key]
            self.assertEqual((row['b'], row['c'], row['delta_pp']), outcomes)
            self.assertEqual((row['retained'], row['dropped'], row['p']), (2, 1, 1))
        mean = by_analysis['mean', None]
        self.assertEqual((mean['delta_pp'], mean['retained'], mean['dropped']), (50, 2, 1))
        self.assertEqual((mean['b'], mean['c'], mean['p'], mean['p_holm'], mean['verdict']),
                         (None, None, None, None, 'descriptive'))

    def test_repeat_and_sampling_seed_keys_do_not_pair_unmatched_attempts(self):
        a = self.write_run('A', [result('x', 'wrong_answer', 1, 0), result('x', 'pass', 1, 1),
                                 result('x', 'pass', 2, 0), result('y', 'pass', 1, 0)])
        b = self.write_run('B', [result('x', 'pass', 1, 1), result('x', 'pass', 1, 2),
                                 result('x', 'wrong_answer', 2, 0), result('y', 'pass', 2, 0)])
        majority, mean, seed1, seed2 = self.load_comparison(a, b)
        self.assertEqual((majority['b'], majority['c'], majority['delta_pp']), (1, 0, 100))
        self.assertEqual(mean['delta_pp'], 50)
        self.assertEqual((seed1['b'], seed1['c'], seed1['delta_pp']), (0, 0, 0))
        self.assertEqual((seed2['b'], seed2['c'], seed2['delta_pp']), (1, 0, 100))
        self.assertTrue(all((r['retained'], r['dropped']) == (1, 1)
                            for r in (majority, mean, seed1, seed2)))

    def test_mean_delta_is_descriptive_and_never_carries_a_verdict_of_its_own(self):
        a = self.write_run('A', [result(str(i), 'pass' if i < 6 and seed <= 3 else 'wrong_answer', seed)
                                 for seed in range(1, 5) for i in range(10)])
        b = self.write_run('B', [result(str(i), 'pass' if seed <= 2 else 'wrong_answer', seed)
                                 for seed in range(1, 5) for i in range(10)])
        majority, mean, *_ = self.load_comparison(a, b)
        self.assertEqual((majority['delta_pp'], mean['delta_pp']), (60, -5))
        # The majority test favours A; the descriptive mean gap points the other
        # way, so it must not be printed with a verdict that could be misread.
        self.assertEqual((majority['verdict'], mean['verdict']), ('significant', 'descriptive'))
        self.assertIsNone(mean['family_size'])
        self.assertEqual(majority['family_size'], 1)
        explicit = self.load_comparison(a, b, '--family-size', 1)
        self.assertIsNone(next(row for row in explicit if row['analysis'] == 'mean')['family_size'])
        self.assertEqual((mean['p'], mean['p_holm'], mean['b'], mean['c'], mean['test_basis']),
                         (None, None, None, None, None))
        proc = self.compare(a, b, output_json=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        mean_line = next(line for line in proc.stdout.splitlines() if '[mean Δ, descriptive]' in line)
        self.assertIn('Δ=-5.00 pp', mean_line)
        self.assertNotIn('p=', mean_line)
        self.assertNotIn('significant', mean_line.replace('descriptive', ''))

    def test_holm_family_size_is_per_seed_and_aggregate_method(self):
        left = [result(str(i), 'pass', seed) for seed in (1, 2) for i in range(8)]
        right = [result(str(i), 'wrong_answer', seed) for seed in (1, 2) for i in range(8)]
        a, b, c = self.write_run('A', left), self.write_run('B', right), self.write_run('C', right[:8])
        rows = self.load_comparison(a, b, c)
        self.assertEqual(len(rows), 12)
        for row in (r for r in rows if r['analysis'] != 'mean'):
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

    def test_primary_seed_marks_the_claim_rows_and_everything_else_is_sensitivity(self):
        rows = [result(str(i), 'pass', seed) for seed in (1, 2) for i in range(8)]
        a = self.write_run('A', [{'type': 'manifest', 'sampling_seeds': [2, 1], 'suite': 's'}, *rows])
        b = self.write_run('B', [dict(row, score={'status': 'wrong_answer'}) for row in rows])
        by_key = {(r['analysis'], r['sampling_seed']): r for r in self.load_comparison(a, b)}
        self.assertEqual(by_key['seed', 2]['role'], 'claim')  # first manifest seed of the first file
        self.assertEqual({k: r['role'] for k, r in by_key.items() if k != ('seed', 2)},
                         {('seed', 1): 'sensitivity', ('majority', None): 'sensitivity',
                          ('mean', None): 'sensitivity'})
        proc = subprocess.run([sys.executable, '-B', '-m', 'bench', 'compare', '--primary-seed', '1',
                               str(a), str(b)], capture_output=True, text=True, timeout=10)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn('[seed 1 CLAIM]', proc.stdout)
        self.assertIn('[seed 2 sensitivity]', proc.stdout)
        proc = subprocess.run([sys.executable, '-B', '-m', 'bench', 'compare', '--primary-seed', '9',
                               str(a), str(b)], capture_output=True, text=True, timeout=10)
        self.assertEqual(proc.returncode, 2)
        self.assertIn('not a sampling seed', proc.stderr)

    def test_default_claim_seed_does_not_depend_on_file_order(self):
        rows = [result(str(i), 'pass', seed) for seed in (1, 2) for i in range(8)]
        a = self.write_run('A', [{'type': 'manifest', 'sampling_seeds': [2, 1], 'suite': 's'}, *rows])
        b = self.write_run('B', [{'type': 'manifest', 'sampling_seeds': [1, 2], 'suite': 's'}, *rows])
        for first, second in ((a, b), (b, a)):
            proc = self.compare(first, second)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            roles = {(r['analysis'], r['sampling_seed']): r['role'] for r in json.loads(proc.stdout)}
            self.assertEqual(roles['seed', 1], 'claim')  # no common first seed: 42 absent, smallest wins
            self.assertEqual(roles['seed', 2], 'sensitivity')
            self.assertIn('different first sampling seeds', proc.stderr)

    def test_budget_stop_on_a_later_seed_scores_fail_and_keeps_all_claim_tasks(self):
        tasks = [str(i) for i in range(20)]
        manifest = {'type': 'manifest', 'task_ids': tasks, 'suite': 's', 'repeat': 1,
                    'sampling_seeds': [42, 43]}
        full = [result(t, 'pass', seed) for seed in (42, 43) for t in tasks]
        stopped = [result(t, 'pass', 42) for t in tasks] + [result(t, 'pass', 43) for t in tasks[:10]]
        stopped.append({'type': 'stop', 'reason': 'time_budget'})
        a = self.write_run('A', [manifest, *stopped])
        b = self.write_run('B', [manifest, *full])
        proc = self.compare(a, b)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        rows = {(r['analysis'], r['sampling_seed']): r for r in json.loads(proc.stdout)}
        claim = rows['seed', 42]
        self.assertEqual(claim['role'], 'claim')
        self.assertEqual(claim['c'], 0)
        self.assertEqual(rows['seed', 43]['c'], 10)
        for row in rows.values():
            self.assertEqual((row['retained'], row['dropped']), (20, 0))
            self.assertFalse(row['incomplete'])
            self.assertEqual(row['family_size_source'], 'implicit')
            self.assertEqual(row['family_size'], None if row['p'] is None else 1)
            self.assertEqual(row['time_budget_failures'],
                             {'a': 0 if row['sampling_seed'] == 42 else 10, 'b': 0})
        warning = '10 attempts interrupted or left unrun by time_budget; scored FAIL'
        self.assertIn(warning, proc.stderr)
        self.assertNotIn('no recorded stop', proc.stderr)

    def test_infrastructure_stop_overrides_budget_stop_in_both_orders(self):
        manifest = {'type': 'manifest', 'suite': 's', 'task_ids': ['x', 'y']}
        peer = self.write_run('peer', [manifest, result('x', 'pass'), result('y', 'pass')])
        for reasons in (('time_budget', 'error_requires_inspection'),
                        ('error_requires_inspection', 'time_budget')):
            with self.subTest(reasons=reasons):
                stops = [{'type': 'stop', 'reason': reason} for reason in reasons]
                stopped = self.write_run('stopped', [manifest, result('x', 'pass'), *stops])
                row, = self.load_comparison(stopped, peer)
                self.assertEqual((row['retained'], row['dropped']), (1, 1))
                self.assertEqual(row['time_budget_failures'], {'a': 0, 'b': 0})

    def test_unevaluable_pairs_are_flagged_in_json_and_crashed_runs_warn(self):
        manifest = {'type': 'manifest', 'task_ids': ['x', 'y', 'z'], 'suite': 's', 'repeat': 1,
                    'sampling_seeds': [42]}
        crashed = self.write_run('A', [manifest, result('x', 'pass')])  # no stop row: a crash
        excluded = self.write_run('B', [dict(manifest), *[result(t, 'infra_error') for t in 'xyz']])
        proc = self.compare(crashed, excluded)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(json.loads(proc.stdout)[0]['unevaluable'])
        self.assertIn('2 planned attempts have no result and no recorded stop', proc.stderr)
        stopped = self.write_run('C', [manifest, result('x', 'pass'), {'type': 'stop', 'reason': 'time_budget'}])
        self.assertNotIn('no recorded stop', self.compare(stopped, excluded).stderr)

    def test_runs_without_a_manifest_suite_warn(self):
        a = self.write_run('A', [result('x', 'pass')])
        b = self.write_run('B', [result('x', 'wrong_answer')])
        self.assertIn('no manifest suite', self.compare(a, b).stderr)

    def test_runs_with_no_shared_sampling_seed_are_an_error(self):
        a = self.write_run('A', [result('x', 'pass', 42)])
        b = self.write_run('B', [result('x', 'pass', 7)])
        proc = self.compare(a, b)
        self.assertEqual(proc.returncode, 2)
        self.assertIn('share no sampling seed', proc.stderr)

    def test_unknown_status_and_legacy_null_error_and_empty_file(self):
        a = self.write_run('A', [result('x', 'pass')])
        bad = self.write_run('B', [result('x', 'passed')])
        proc = self.compare(a, bad)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("unknown score.status 'passed'", proc.stderr)
        legacy = self.write_run('C', [{'type': 'result', 'task': 'x', 'sampling_seed': 42,
                                       'repeat': 0, 'error': None, 'score': {'functional_pass': True}}])
        row, = self.load_comparison(a, legacy)
        self.assertEqual((row['retained'], row['b'], row['c']), (1, 0, 0))
        empty = self.write_run('D', [])
        proc = self.compare(a, empty)
        self.assertEqual(proc.returncode, 2)

    def test_same_file_twice_has_no_discordant_pairs(self):
        a = self.write_run('A', [result('x', 'pass'), result('y', 'wrong_answer')])
        row, = self.load_comparison(a, a)
        self.assertEqual((row['b'], row['c'], row['p'], row['verdict']), (0, 0, 1, 'not established'))

    def test_different_planned_tasks_or_protocols_warn_on_stderr(self):
        a = self.write_run('A', [{'type': 'manifest', 'task_ids': ['x', 'y'], 'protocol': 'p1'},
                                 result('x', 'pass'), result('y', 'pass')])
        b = self.write_run('B', [{'type': 'manifest', 'task_ids': ['x', 'z'], 'protocol': 'p2'},
                                 result('x', 'pass'), result('z', 'pass')])
        proc = self.compare(a, b)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn('planned different task sets', proc.stderr)
        self.assertIn("different protocols ('p1' vs 'p2')", proc.stderr)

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
