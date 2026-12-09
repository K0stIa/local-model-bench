import json
from pathlib import Path
from random import Random
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from bench.report_matrix import build_matrix, load_matrix, markdown_report, model_summary
from bench.stats import Run, _student_t_975, compare_runs, seed_interval_condition
from scripts.audit_independent import audit_matrix
from scripts.mde import minimum_detectable_effect


FIXTURES = Path(__file__).parent / 'fixtures' / 'independent_audit' / 'raw'


def make_runs(*models):
    return [Run(Path(f'{i}.jsonl'), 'assist-mini', {
        (str(task), seed, 0): value for seed, outcomes in seeds.items()
        for task, value in enumerate(outcomes)
    }) for i, seeds in enumerate(models)]


def matrix(runs):
    return build_matrix(runs, compare_runs(runs, allow_unpaired=True),
                        [model_summary(run, []) for run in runs])


def write_runs(directory, runs):
    paths = []
    for run in runs:
        path = Path(directory) / run.path
        paths.append(path)
        manifest = dict(type='manifest', model=run.path.stem, suite=run.suite,
                        task_ids=sorted({key[0] for key in run.attempts}), repeat=1,
                        seed=42, sampling_seeds=sorted(run.seeds))
        rows = [manifest]
        for (task, seed, repeat), value in run.attempts.items():
            rows.append(dict(type='result', task=task, repeat=repeat, request={'seed': seed},
                             response={'choices': [{'message': {}}]},
                             score=dict(functional_pass=value, strict_pass=value)))
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
    return paths


class ReportMatrixTest(unittest.TestCase):
    def test_template_arrows_ties_and_wording(self):
        data = matrix(make_runs({42: [True] * 32}, {42: [False] * 32},
                                {42: [False] * 31 + [True]}, {42: [False] * 32}))
        text = markdown_report(data)
        self.assertEqual(re.findall(r'^- (M\d+ > M\d+)$', text, re.M),
                         ['M1 > M2', 'M1 > M3', 'M1 > M4'])
        self.assertIn('Tie group: M2, M3, M4', text)
        self.assertIn('difference not established (\u0440\u0456\u0437\u043d\u0438\u0446\u044f \u043d\u0435 \u0434\u043e\u0432\u0435\u0434\u0435\u043d\u0430)', text)
        self.assertRegex(text, r'(?s)benchmark sample.*## Pass@1.*## Pairwise significance matrix.*'
                               r'## Ranking.*## Sample-size limitations')
        self.assertNotRegex(text, r'(?i)\b(better|higher|best|outperforms|beats|wins|equivalent)\b')

    def test_fixed_random_arrows_require_significant_comparison(self):
        rng = Random(13)
        for _ in range(40):
            runs = make_runs(*({42: [rng.random() < rate for _ in range(24)]}
                               for rate in (0.1, 0.4, 0.6, 0.9)))
            rows = compare_runs(runs)
            text = markdown_report(build_matrix(runs, rows, [model_summary(run, []) for run in runs]))
            for left, right in re.findall(r'^- M(\d+) > M(\d+)$', text, re.M):
                files = {str(runs[int(index) - 1].path) for index in (left, right)}
                row = next(row for row in rows if {row.file_a, row.file_b} == files)
                self.assertEqual(row.verdict, 'significant')

    def test_seed_interval_touch_zero_fewer_separated_and_overlap(self):
        def scores(*passes):
            return {i + 42: [True] * k + [False] * (20 - k) for i, k in enumerate(passes)}

        # Critical values from the inverse central Student t CDF at probability 0.95.
        self.assertAlmostEqual(_student_t_975(2), 4.30265272975, places=9)
        self.assertAlmostEqual(_student_t_975(3), 3.18244630528, places=9)
        with patch('bench.stats._student_t_975', return_value=3**0.5):
            runs = make_runs(scores(5, 6, 7), scores(7, 8, 9))
            self.assertEqual(seed_interval_condition(*runs, 42)['status'], 'overlap')
        for left, right, status, verdict in [
            ((20, 20, 20), (1, 2, 3), 'seed variance not observed', 'significant'),
            ((20, 19), (1, 2), 'not applicable: fewer than 3 retained shared seeds', 'significant'),
            ((20, 19, 18), (1, 2, 3), 'separated', 'significant'),
            ((20, 2, 18), (1, 19, 3), 'overlap', 'not established'),
        ]:
            with self.subTest(status=status):
                data = matrix(make_runs(scores(*left), scores(*right)))
                self.assertEqual(data['pairs'][0]['verdict'], verdict)
                text = markdown_report(data)
                self.assertIn(status, text)
                self.assertIn('Sensitivity analyses (non-claim)', text)
                self.assertIn('point estimate only; not tested', text)
                self.assertEqual(bool(data['ranking']), verdict == 'significant')

    def test_holm_counts_all_15_and_suppresses_raw_significance(self):
        data = matrix(make_runs({42: [True] * 6}, *({42: [False] * 6} for _ in range(5))))
        self.assertEqual(data['family_size'], 15)
        self.assertLess(data['pairs'][0]['p'], 0.05)
        self.assertGreaterEqual(data['pairs'][0]['p_holm'], 0.05)
        self.assertFalse(data['ranking'])

    def test_mde_notes_strict_threshold_and_unreachable(self):
        runs = make_runs({42: [True] * 20 + [False] * 20},
                         {42: [False] * 20 + [True] * 20})
        data = matrix(runs)
        self.assertEqual(data['mde_scenarios'][0]['mde_pp'], [
            None if (mde := minimum_detectable_effect(40, q)) is None else 100 * mde
            for q in (0.1, 0.2, 0.3)])
        self.assertEqual(data['pairs'][0]['discordance'], 1)
        self.assertIn('observed gap 0.0 pp is below the MDE', markdown_report(data))
        for mde, expected in [(10, False), (9, False), (11, True)]:
            with patch('bench.report_matrix._mde_pp', return_value=mde):
                boundary = matrix(make_runs({42: [True] + [False] * 9}, {42: [False] * 10}))
                self.assertEqual('is below the MDE' in markdown_report(boundary), expected)
        self.assertNotIn('is below the MDE', markdown_report(matrix(make_runs(
            {42: [False] * 4}, {42: [False] * 4}))))

    def test_unevaluable_not_tied_and_incomplete_warning(self):
        data = matrix(make_runs({42: [None, True]}, {42: [False, False]}, {43: [True, True]}))
        self.assertEqual([pair['verdict'] for pair in data['pairs']],
                         ['not established', 'not evaluable', 'not evaluable'])
        self.assertIn('not evaluable; underpowered / incomplete', markdown_report(data))
        self.assertIn('difference not established (\u0440\u0456\u0437\u043d\u0438\u0446\u044f \u043d\u0435 \u0434\u043e\u0432\u0435\u0434\u0435\u043d\u0430); underpowered / incomplete',
                      markdown_report(data))
        self.assertEqual(data['pairs'][2]['p_holm'], 1)

    def assert_auditor_agrees(self, paths):
        data = load_matrix(paths)
        independent = audit_matrix(paths, data['primary_seed'])
        for key in ('models', 'pairs'):
            for actual, expected in zip(data[key], independent[key], strict=True):
                for field, value in expected.items():
                    if isinstance(value, list):
                        for a, b in zip(actual[field], value, strict=True):
                            self.assertAlmostEqual(a, b)
                    elif isinstance(value, float):
                        self.assertAlmostEqual(actual[field], value)
                    else:
                        self.assertEqual(actual[field], value)
        return data

    def test_auditor_on_existing_raw_fixture(self):
        for suite in ('assist-mini', 'bfcl', 'humanevalplus'):
            with self.subTest(suite=suite):
                self.assert_auditor_agrees(sorted(FIXTURES.glob(f'*/full-{suite}.jsonl')))

    def test_multi_seed_pass_at_one_uses_bootstrap_not_wilson(self):
        with TemporaryDirectory() as directory:
            paths = write_runs(directory, make_runs({42: [True, True], 43: [True, False]},
                                                    {42: [False, False], 43: [True, False]}))
            data = self.assert_auditor_agrees(paths)
        self.assertEqual(data['models'][0]['pass_at_1'], 0.75)
        self.assertEqual(data['models'][0]['ci'], [0.5, 1.0])
        self.assertIn('95% task-cluster bootstrap (seed-averaged)', markdown_report(data))

    def test_auditor_and_manual_three_pair_binomial_values(self):
        with TemporaryDirectory() as directory:
            paths = write_runs(directory, make_runs({42: [True] * 10},
                                                    {42: [False] * 10},
                                                    {42: [True] * 3 + [False] * 7}))
            data = self.assert_auditor_agrees(paths)
        # 2 * C(d,0) / 2**d for d=10, 7, 3 respectively; Holm multiplies by 3, 2, 1.
        expected = [(10, 0, 2/1024, 6/1024), (7, 0, 2/128, 4/128), (0, 3, 2/8, 2/8)]
        for row, values in zip(data['pairs'], expected, strict=True):
            self.assertEqual(tuple(row[key] for key in ('b', 'c', 'p', 'p_holm')), values)

    def test_legacy_cli_compare_and_report_markdown_byte_goldens(self):
        paths = list(map(str, sorted(FIXTURES.glob('*/full-assist-mini.jsonl'))))
        command = [sys.executable, '-B', '-m', 'bench']
        compared = subprocess.run(command + ['compare', *paths], capture_output=True, check=True)
        self.assertEqual(compared.stdout, (
            f'{paths[0]} vs {paths[1]} [seed 42 CLAIM] b=1 c=1 p=1 p_holm=1 '
            'Δ=+0.00 pp retained=3 dropped=0 not established\n').encode())
        self.assertEqual(compared.stderr, b'note: Holm family size is 1 (implicit, from the supplied '
                         b'files); use --family-size to check the planned size\n')
        reported = subprocess.check_output(command + ['report', paths[0], '--format', 'markdown'])
        self.assertEqual(reported, (
            'Brackets show the 95% Wilson score interval for a proportion over tasks; with several '
            'seeds or repeats the pooled attempts are treated as independent, so the interval is too narrow.\n\n'
            '| Metric | Proportion |\n| --- | ---: |\n'
            '| pass@1 without exclusions | 0.6667 [0.2077; 0.9385] |\n'
            '| pass@1 with exclusions | 0.6667 [0.2077; 0.9385] |\n\n'
            'Mean functional pass@1 across seeds (95% task-bootstrap CI): 0.6667 [0.0000; 1.0000]\n'
            '3 retained tasks; 2000/2000 usable draws. Method: 95% task-cluster percentile bootstrap; '
            'seed spread is model noise.\n- Seed 42: 0.6667 (3 tasks)\n'
            'Model noise (between-seed SD and range): n/a\n').encode())

    def test_ambiguous_sensitivity_preserves_time_budget_failures(self):
        with TemporaryDirectory() as directory:
            paths = write_runs(directory, make_runs({42: [True] * 4}, {42: [False] * 4}))
            rows = [json.loads(line) for line in paths[1].read_text().splitlines()]
            rows[1]['score']['status'] = 'unknown'
            rows[2]['score'].update(status='unknown', budget_interrupted=True)
            rows.pop()
            rows.append({'type': 'stop', 'reason': 'time_budget'})
            paths[1].write_text(''.join(json.dumps(row) + '\n' for row in rows))
            data = load_matrix(paths)
        self.assertEqual(data['pairs'][0]['retained'], 4)
        self.assertEqual(data['sensitivity'][0]['analysis'], 'ambiguous outcomes excluded')
        self.assertEqual(data['sensitivity'][0]['retained'], 3)
        self.assertEqual(data['sensitivity'][0]['b'], 3)

    def test_cli_json_round_trip_and_markdown_numbers(self):
        paths = sorted(FIXTURES.glob('*/full-assist-mini.jsonl'))
        command = [sys.executable, '-B', '-m', 'bench', 'report-matrix', *map(str, paths),
                   '--primary-seed', '42']
        payload = json.loads(subprocess.check_output(command + ['--format', 'json']))
        self.assertEqual(payload, load_matrix(paths, 42))
        with TemporaryDirectory() as directory:
            output = Path(directory) / 'report.md'
            subprocess.run(command + ['--output', str(output)], check=True)
            text = output.read_text(encoding='utf-8')
        row = payload['pairs'][0]
        self.assertIn(' | '.join(str(row[key]) for key in ('b', 'c', 'p', 'p_holm', 'delta_pp')), text)
        for model in payload['models']:
            low, high = model['ci']
            self.assertIn(f"{model['pass_at_1']:.4f} [{low:.4f}; {high:.4f}]", text)
