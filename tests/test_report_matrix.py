from fractions import Fraction
import inspect
from itertools import permutations
import json
import os
from pathlib import Path
from random import Random
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from bench.report_matrix import _number, build_matrix, load_matrix, markdown_report, model_summary
from bench.stats import Run, _student_t_975, compare_runs, read_run, seed_interval_condition
from scripts.audit_independent import audit_matrix, matrix_attempts, matrix_discrepancies
from scripts.mde import minimum_detectable_effect


FIXTURES = Path(__file__).parent / 'fixtures' / 'independent_audit' / 'raw'


def make_runs(*models):
    return [Run(Path(f'{i}.jsonl'), 'assist-mini', {
        (str(task), seed, 0): value for seed, outcomes in seeds.items()
        for task, value in enumerate(outcomes)
    }) for i, seeds in enumerate(models)]


def matrix(runs):
    return build_matrix(runs, compare_runs(runs, allow_unpaired=True),
                        [model_summary(run) for run in runs])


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
                             wall_s=0, response={'choices': [{'message': {}}]},
                             score=dict(functional_pass=value, strict_pass=value)))
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
    return paths


def expanded_fixture_main(raw, output, fmt):
    import scripts.summarize_expanded as module

    suites = {}
    models = sorted(path.name for path in raw.iterdir())
    for suite in ("humanevalplus", "bfcl", "assist-mini"):
        tasks = []
        for path in sorted((raw / models[0]).glob(f"full-{suite}*.jsonl")):
            rows = (json.loads(line) for line in path.read_text().splitlines())
            for row in rows:
                if row["type"] != "result":
                    continue
                key, request = row["task"], row["request"]
                system, *messages = request["messages"]
                task = {"id": key, "system": system["content"], "messages": messages}
                if suite == "bfcl":
                    task.update(category=key.removeprefix("bfcl_").rsplit("_", 1)[0], tools=request["tools"])
                elif suite == "assist-mini":
                    task["category"] = key.split("/")[1]
                else:
                    task["source"] = {"base_input": [[1]], "plus_input": []}
                tasks.append(task)
        suites[suite] = tasks
    with (patch.object(module, "MODELS", models),
          patch.object(module, "SUITES", {suite: len(tasks) for suite, tasks in suites.items()}),
          patch.object(module, "load_suite", side_effect=suites.__getitem__),
          patch.object(sys, "argv", [module.__file__, "--input-root", str(raw),
                                     "--output", str(output), "--format", fmt])):
        module.main()


def legacy_outputs(root, output_dir):
    raw = FIXTURES.resolve()
    assist = sorted(raw.glob('*/full-assist-mini.jsonl'))
    human = sorted(raw.glob('*/full-humanevalplus*.jsonl'))
    bench = [sys.executable, '-B', '-m', 'bench']
    commands = {
        'compare-two.txt': bench + ['compare', *assist],
        'compare-three.txt': bench + ['compare', *human],
        'compare-explicit.txt': bench + ['compare', *human, '--family-size', '3'],
        'compare.json': bench + ['compare', *human, '--family-size', '3', '--json'],
        'report.json': bench + ['report', assist[0], '--format', 'json'],
        'report.md': bench + ['report', assist[0], '--format', 'markdown'],
    }
    fixture_cli = ('import json, sys\nfrom pathlib import Path\nfrom unittest.mock import patch\n'
                   + inspect.getsource(expanded_fixture_main)
                   + '\nexpanded_fixture_main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])')
    outputs = {}
    for name, command in commands.items():
        result = subprocess.run(command, cwd=root, capture_output=True, check=True)
        outputs[name] = result.stdout
        outputs[name + '.stderr'] = result.stderr
    for fmt in ('json', 'markdown'):
        name = f'expanded.{fmt}'
        output = output_dir / name
        result = subprocess.run([sys.executable, '-B', '-c', fixture_cli, raw, output, fmt],
                                cwd=root, capture_output=True, check=True)
        outputs[name] = output.read_bytes()
        outputs[name + '.stdout'] = result.stdout
        outputs[name + '.stderr'] = result.stderr
    return outputs


class ReportMatrixTest(unittest.TestCase):
    def assert_rendering(self, data, text=None):
        if text is None:
            text = markdown_report(data)
        self.assertNotRegex(text, r'(?i)\b(better|higher|best|outperforms?|beats|wins|superior|'
                                  r'leads|leading|top|worse|lower|equals?|equivalent|no difference|'
                                  r'identical|tie breaker|stronger|ahead|dominat\w*)\b|>=|\u227b|'
                                  r'\u043a\u0440\u0430\u0449|\u043d\u0430\u0439\u043a\u0440\u0430\u0449|'
                                  r'\u0432\u0438\u0449|\u043b\u0456\u0434\u0435\u0440|'
                                  r'\u0441\u0438\u043b\u044c\u043d\u0456\u0448|\u043f\u0435\u0440\u0435\u0432\u0430\u0436')
        ranking = text.split('## Ranking\n', 1)[1].split('\n## ', 1)[0]
        expected = []
        for row in data['pairs']:
            if row['verdict'] != 'significant' or row['seed_interval']['status'] == 'overlap':
                continue
            winner, loser = row['model_a'], row['model_b']
            if row['delta_pp'] < 0:
                winner, loser = loser, winner
            arrow = f'- {winner} > {loser}'
            if row['incomplete']:
                arrow += f" (underpowered / incomplete: {row['dropped']} dropped)"
            expected.append(arrow)
            self.assertFalse(row['gap_below_mde'])
            self.assertNotIn(f"- {row['model_a']} / {row['model_b']}:", text)
        self.assertEqual([line for line in text.splitlines() if ' > ' in line], expected)
        self.assertEqual([line for line in ranking.splitlines() if ' > ' in line], expected)
        standing = ranking.split('### Standing\n', 1)[1]
        self.assertEqual(re.findall(r'^- (M\d+):', standing, re.M),
                         [model['id'] for model in data['models']])
        return text

    def test_template_arrows_ties_and_wording(self):
        data = matrix(make_runs({42: [True] * 32}, {42: [False] * 32},
                                {42: [False] * 31 + [True]}, {42: [False] * 32}))
        text = self.assert_rendering(data)
        self.assertEqual(re.findall(r'^- (M\d+ > M\d+)$', text, re.M),
                         ['M1 > M2', 'M1 > M3', 'M1 > M4'])
        self.assertIn('Tie group: M2, M3, M4', text)
        self.assertIn('difference not established (\u0440\u0456\u0437\u043d\u0438\u0446\u044f \u043d\u0435 \u0434\u043e\u0432\u0435\u0434\u0435\u043d\u0430)', text)
        self.assertRegex(text, r'(?s)benchmark sample.*## Pass@1.*## Pairwise significance matrix.*'
                               r'## Ranking.*## Sample-size limitations')

    def test_tie_groups_ignore_relative_order_of_wins_and_losses(self):
        runs = make_runs(*({42: [True] * passes + [False] * (64 - passes)}
                           for passes in (24, 0, 64, 24, 64, 0)))
        rows = compare_runs(runs, allow_unpaired=True)
        rows.sort(key=lambda row: (row.file_a, row.file_b), reverse=True)
        for first, second in [(('1.jsonl', '3.jsonl'), ('3.jsonl', '5.jsonl')),
                              (('2.jsonl', '3.jsonl'), ('3.jsonl', '4.jsonl'))]:
            i, j = [next(i for i, row in enumerate(rows) if (row.file_a, row.file_b) == pair)
                    for pair in (first, second)]
            if i > j:
                rows[i], rows[j] = rows[j], rows[i]
        data = build_matrix(runs, rows, [model_summary(run) for run in runs])
        a, b = (data['standing'][i] for i in (0, 3))
        for key in ('beats', 'loses_to'):
            self.assertEqual(a[key], b[key][::-1])
        self.assertIn(['M1', 'M4'], data['tie_groups'])

    def test_fixed_random_arrows_require_significant_comparison(self):
        rng = Random(13)
        saw_override = saw_incomplete_arrow = saw_unevaluable = False
        for trial in range(64):
            seeds = tuple(range(42, 42 + (1, 3, 5, 6)[trial % 4]))
            runs = make_runs(*({seed: [None if task == model else rng.random() <
                                      (1 - rate if seed == 43 and trial % 4 == 1 else rate)
                                      for task in range(32)] for seed in seeds}
                               for model, rate in enumerate((0.05, 0.3, 0.7, 0.95))),
                             {45: [True] * 32})
            rows = compare_runs(runs, allow_unpaired=True)
            data = build_matrix(runs, rows, [model_summary(run) for run in runs])
            arrows = {(arrow['winner'], arrow['loser']) for arrow in data['ranking']}
            for raw, row in zip((r for r in rows if r.role == 'claim'), data['pairs'], strict=True):
                a, b = row['model_a'], row['model_b']
                interval = row['seed_interval']
                overlap = interval['status'] == 'overlap'
                direction = 'a' if raw.delta_pp is not None and raw.delta_pp > 0 else 'b'
                if interval['status'] == 'separated':
                    left, right = interval['intervals']
                    higher = 'a' if left[0] > right[1] else 'b'
                    self.assertEqual(interval['higher'], higher)
                    agrees = higher == direction
                else:
                    self.assertIsNone(interval['higher'])
                    agrees = True
                significant = raw.verdict == 'significant'
                conflict = row.get('seed_interval_direction_conflict', False)
                self.assertEqual(conflict, significant and not agrees)
                expected = significant and not overlap and agrees and not conflict
                arrow = (a, b) if direction == 'a' else (b, a)
                self.assertEqual(arrow in arrows, expected)
                self.assertNotIn(arrow[::-1], arrows)
                saw_override |= significant and overlap
                saw_incomplete_arrow |= expected and row['incomplete']
                saw_unevaluable |= row['unevaluable']
            self.assert_rendering(data)
        self.assertTrue(saw_override and saw_incomplete_arrow and saw_unevaluable)

    def test_outlier_claim_seed_cannot_reverse_separated_intervals(self):
        left = {42: [True] * 45 + [False] * 55, **{s: [True] * 100 for s in range(43, 47)}}
        right = {42: [True] * 55 + [False] * 45, **{s: [False] * 100 for s in range(43, 47)}}
        with TemporaryDirectory() as directory:
            data = self.assert_auditor_agrees(write_runs(directory, make_runs(left, right)))
        row = data['pairs'][0]
        self.assertEqual((row['b'], row['c'], row['delta_pp']), (0, 10, -10))
        self.assertEqual(row['p_holm'], 2 / 2**10)
        self.assertLess(row['p_holm'], 0.05)
        interval = row['seed_interval']
        self.assertEqual(interval['status'], 'separated')
        self.assertGreater(interval['intervals'][0][0], interval['intervals'][1][1])
        self.assertEqual(row['verdict'], 'not established')
        self.assertEqual(interval['higher'], 'a')
        self.assertTrue(row['seed_interval_direction_conflict'])
        self.assertFalse(data['ranking'])
        self.assertIn('seed intervals point the other way', self.assert_rendering(data))

    def test_five_seed_agreement_keeps_arrow_for_second_model(self):
        weaker = {s: [True] * (s - 42) + [False] * (62 - s) for s in range(42, 47)}
        stronger = {s: [True] * (62 - s) + [False] * (s - 42) for s in range(42, 47)}
        data = matrix(make_runs(weaker, stronger))
        row = data['pairs'][0]
        self.assertLess(row['p_holm'], 0.05)
        self.assertEqual(row['seed_interval']['status'], 'separated')
        self.assertEqual(row['seed_interval']['higher'], 'b')
        self.assertFalse(row.get('seed_interval_direction_conflict', False))
        self.assertEqual(row['verdict'], 'significant')
        self.assertIn('- M2 > M1', self.assert_rendering(data))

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
            with self.subTest(status=status), TemporaryDirectory() as directory:
                data = self.assert_auditor_agrees(write_runs(directory, make_runs(scores(*left), scores(*right))))
                self.assertEqual(data['pairs'][0]['verdict'], verdict)
                text = self.assert_rendering(data)
                self.assertIn(status, text)
                self.assertIn('Sensitivity analyses (non-claim)', text)
                self.assertIn('point estimate only; not tested', text)
                self.assertEqual(bool(data['ranking']), verdict == 'significant')

    def test_seed_interval_positive_gap_inside_and_outside_touch_tolerance(self):
        runs = make_runs(*({42: [True] * a + [False] * (20 - a),
                            43: [True] * b + [False] * (20 - b),
                            44: [True] * c + [False] * (20 - c)}
                           for a, b, c in ((5, 6, 7), (7, 8, 9))))
        for target_gap, expected in ((5e-15, 'overlap'), (2e-14, 'separated')):
            with self.subTest(target_gap=target_gap), patch(
                'bench.stats._student_t_975', return_value=3**0.5 * (1 - target_gap / 0.1)
            ):
                interval = seed_interval_condition(*runs, 42)
                left, right = interval['intervals']
                gap = right[0] - left[1]
                self.assertGreater(gap, 0)
                self.assertEqual(gap < 1e-14, expected == 'overlap')
                self.assertEqual(interval['status'], expected)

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
        self.assertIn('observed gap 0 pp is below the Holm-level MDE', self.assert_rendering(data))
        for mde, expected in [(10, False), (9, False), (11, True)]:
            with patch('bench.report_matrix._mde_pp', return_value=mde):
                boundary = matrix(make_runs({42: [True] + [False] * 9}, {42: [False] * 10}))
                self.assertEqual('is below the Holm-level MDE' in self.assert_rendering(boundary), expected)
        for left, right, discordance in [([False] * 4, [False] * 4, '0'),
                                         ([True] * 4, [False] * 4, '1')]:
            with self.subTest(discordance=discordance):
                unreachable = matrix(make_runs({42: left}, {42: right}))
                self.assertTrue(unreachable['pairs'][0]['mde_unreachable'])
                self.assertTrue(unreachable['pairs'][0]['gap_below_mde'])
                text = self.assert_rendering(unreachable)
                self.assertIn(f'| M1 | M2 | 4 | {discordance} | unreachable | unreachable |', text)
                self.assertIn('Holm-level MDE is unreachable at the observed discordance', text)
                self.assertIn('NOT evidence of equality', text)

    def test_gap_between_unadjusted_and_holm_mde_gets_note(self):
        left = [True] * 29 + [False] * 11
        right = [not outcome for outcome in left]
        runs = make_runs({42: left}, *({42: right},) * 5)
        with TemporaryDirectory() as directory:
            paths = write_runs(directory, runs)
            data = self.assert_auditor_agrees(paths)
            independent = audit_matrix(paths)
        row = data['pairs'][0]
        self.assertEqual(data['family_size'], 15)
        self.assertEqual(row['verdict'], 'not established')
        expected = 100 * minimum_detectable_effect(40, 1, alpha=Fraction(1, 300))
        self.assertEqual(row['observed_mde_holm_pp'], expected)
        self.assertFalse(row['mde_holm_unreachable'])
        self.assertNotIn('observed_mde_holm_pp', independent['pairs'][0])
        self.assertLess(row['observed_mde_pp'], row['delta_pp'])
        self.assertLess(row['delta_pp'], expected)
        note = next(line for line in self.assert_rendering(data).splitlines() if line.startswith('- M1 / M2:'))
        self.assertIn(f"unadjusted MDE: {_number(row['observed_mde_pp'])} pp", note)
        self.assertIn(f'Holm-level MDE: {_number(expected)} pp', note)
        self.assertIn('NOT evidence of equality', note)

    def test_holm_mde_unreachable_when_unadjusted_is_reachable(self):
        data = matrix(make_runs({42: [True] * 6}, {42: [False] * 6}, {42: [False] * 6}))
        row = data['pairs'][0]
        self.assertAlmostEqual(row['observed_mde_pp'], 92.7)
        self.assertIsNone(row['observed_mde_holm_pp'])
        self.assertTrue(row['mde_holm_unreachable'])
        text = self.assert_rendering(data)
        self.assertIn('| M1 | M2 | 6 | 1 | 92.7 | unreachable |', text)
        self.assertIn('unadjusted MDE: 92.7 pp; Holm-level MDE: unreachable', text)

    def test_significant_gap_below_mde_has_no_note(self):
        data = matrix(make_runs({42: [True] * 24 + [False] * 140},
                                {42: [False] * 24 + [True] * 11 + [False] * 129}))
        row = data['pairs'][0]
        self.assertEqual((row['b'], row['c'], row['verdict']), (24, 11, 'significant'))
        self.assertLess(row['delta_pp'], row['observed_mde_pp'])
        self.assertNotIn('NOT evidence of equality', self.assert_rendering(data))

    def test_partial_tie_has_standing_and_incomplete_arrow_warns(self):
        data = matrix(make_runs({42: [True] * 8 + [None]}, {42: [False] * 9},
                                {42: [True] * 4 + [False] * 5}))
        self.assertEqual(data['ranking'], [dict(winner='M1', loser='M2', incomplete=True, dropped=1)])
        self.assertEqual(data['standing'][0]['beats'], ['M2'])
        self.assertEqual(data['standing'][1]['loses_to'], ['M1'])
        self.assertEqual(data['standing'][2]['not_established_vs'], ['M1', 'M2'])
        text = self.assert_rendering(data)
        self.assertIn('- M3: no established difference from any compared model; difference not established', text)
        self.assertIn('- M1 > M2 (underpowered / incomplete: 1 dropped)', text)
        self.assertIn('(not established vs: M1, M2)', text)
        self.assertIn('- M2: established pairwise claim (established against: M1; not established vs: M3)', text)
        self.assertFalse(data['tie_groups'])

    def test_non_clique_partial_tie_links_and_all_standings(self):
        runs = make_runs({42: [True]}, {42: [True, True]}, {42: [True]})
        runs[2].attempts['1', 42, 0] = runs[2].attempts.pop(('0', 42, 0))
        with TemporaryDirectory() as directory:
            data = self.assert_auditor_agrees(write_runs(directory, runs))
        self.assertEqual([pair['verdict'] for pair in data['pairs']],
                         ['not established', 'not evaluable', 'not established'])
        self.assertEqual(data['tie_groups'], [])
        self.assertEqual(data['partial_ties'], [dict(models=['M1', 'M2', 'M3'],
                                                    linked_pairs=[['M1', 'M2'], ['M2', 'M3']])])
        self.assertIn('Partial tie (not every pair compared as not established): '
                      'M1, M2, M3 (linked pairs: M1~M2, M2~M3)', self.assert_rendering(data))

    def test_unevaluable_not_tied_and_incomplete_warning(self):
        data = matrix(make_runs({42: [None, True]}, {42: [False, False]}, {43: [True, True]}))
        self.assertEqual([pair['verdict'] for pair in data['pairs']],
                         ['not established', 'not evaluable', 'not evaluable'])
        text = self.assert_rendering(data)
        self.assertIn('- M3: no evaluable comparison', text)
        self.assertEqual(data['standing'][2]['not_evaluable_vs'], ['M1', 'M2'])
        self.assertFalse(data['pairs'][2]['mde_unreachable'])
        self.assertFalse(data['pairs'][2]['gap_below_mde'])
        self.assertIn('| M2 | M3 | 0 | n/a | n/a |', text)
        self.assertIn('not evaluable; underpowered / incomplete', text)
        self.assertIn('difference not established (\u0440\u0456\u0437\u043d\u0438\u0446\u044f \u043d\u0435 \u0434\u043e\u0432\u0435\u0434\u0435\u043d\u0430); underpowered / incomplete',
                      text)
        self.assertEqual(data['pairs'][2]['p_holm'], 1)

    def assert_auditor_agrees(self, paths):
        data = load_matrix(paths)
        independent = audit_matrix(paths)
        self.assertEqual(matrix_discrepancies(data, independent), [])
        return data

    def test_auditor_cli_agrees_by_position_and_lists_all_tampering(self):
        paths = sorted(FIXTURES.glob('*/full-assist-mini.jsonl'))
        bench = [sys.executable, '-B', '-m', 'bench']
        audit = [sys.executable, '-B', 'scripts/audit_independent.py', '--matrix', *paths]
        with TemporaryDirectory() as directory:
            report = Path(directory) / 'report.json'
            report.write_bytes(subprocess.check_output(bench + ['report-matrix', *paths, '--format', 'json']))
            result = subprocess.run(audit + ['--report-json', report], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('no discrepancies', result.stderr)
            self.assertEqual(json.loads(result.stdout), audit_matrix(paths))

            left = {9: [True] * 12, 42: [False] * 12}
            right = {9: [False] * 12, 42: [True] * 12}
            paths = write_runs(directory, make_runs(left, right))
            data = load_matrix(paths, 42)
            self.assertEqual(data['ranking'][0]['winner'], 'M2')
            for model in data['models']:
                model['file'] = 'display-only.jsonl'
            report.write_text(json.dumps(data))
            command = audit[:4] + paths + ['--primary-seed', '42', '--report-json', report]
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            data['pairs'][0]['p'] = 1
            arrow = data['ranking'][0]
            arrow['winner'], arrow['loser'] = arrow['loser'], arrow['winner']
            report.write_text(json.dumps(data))
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
            for field in ('pairs[0].p:', 'ranking[0].winner:', 'ranking[0].loser:'):
                self.assertIn(field, result.stderr)

    def test_auditor_legacy_seed_resolution_and_inspection_exclusions(self):
        manifest = dict(type='manifest', suite='assist-mini', sampling_seeds=[9, 42], attempts=[
            dict(task='fallback', seed=9), dict(task='seen', seed=42), dict(task='unrun', seed=9),
        ])
        rows = [manifest, dict(type='result', task='fallback', error=None, score=dict(functional_pass=True)),
                dict(type='result', task='seen', sampling_seed=None, seed=42, score=dict(functional_pass=True)),
                dict(type='stop', reason='error_requires_inspection')]
        with TemporaryDirectory() as directory:
            paths = [Path(directory) / f'{i}.jsonl' for i in range(2)]
            for path in paths:
                path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
            for path in paths:
                run = read_run(path)
                attempts, unrun, first = matrix_attempts(path)
                self.assertEqual(attempts, {(task, repeat, seed): value
                                            for (task, seed, repeat), value in run.attempts.items()})
                self.assertEqual(unrun, {('unrun', 0, 9)})
                self.assertEqual(first, 9)
            self.assertEqual(self.assert_auditor_agrees(paths)['primary_seed'], 9)
            for manifest_seeds, expected in ((dict(profile=dict(seed=7)), 7), ({}, 42)):
                paths[0].write_text(json.dumps(dict(type='manifest', seed=123, **manifest_seeds))
                                    + '\n' + json.dumps(rows[1]) + '\n')
                self.assertEqual(matrix_attempts(paths[0])[0], {('fallback', 0, expected): True})

    def test_auditor_seed_fallbacks_and_interval_cap(self):
        with TemporaryDirectory() as directory:
            for seed, expected in ((42, 42), (12, 9)):
                paths = write_runs(directory, make_runs({9: [True]}, {seed: [False]}))
                self.assertEqual(self.assert_auditor_agrees(paths)['primary_seed'], expected)
            paths = write_runs(directory, make_runs({s: [True] for s in range(32)},
                                                    {s: [False] for s in range(32)}))
            self.assertEqual(audit_matrix(paths)['pairs'][0]['seed_interval']['status'], 'not recomputed')
            with self.assertRaisesRegex(ValueError, 'not a sampling seed'):
                audit_matrix(paths, 999)

    def test_declared_seed_without_result_rows_agrees_with_auditor(self):
        for stop in ('time_budget', 'error_requires_inspection', None):
            with self.subTest(stop=stop), TemporaryDirectory() as directory:
                paths = write_runs(directory, make_runs(*({42: [True] * 8, 43: [True] * 8},) * 2))
                for path in paths:
                    rows = [json.loads(line) for line in path.read_text().splitlines()]
                    rows[0]['sampling_seeds'].append(44)
                    if stop:
                        rows.append(dict(type='stop', reason=stop))
                    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
                    self.assertEqual(read_run(path).seeds, {42, 43, 44})
                data = self.assert_auditor_agrees(paths)
                row = data['pairs'][0]
                excluded = stop == 'error_requires_inspection'
                self.assertEqual(row['seed_interval']['seeds'], [] if excluded else [42, 43, 44])
                self.assertEqual(row['seed_interval']['status'],
                                 'not applicable: fewer than 3 retained shared seeds' if excluded else 'overlap')
                self.assertEqual(row['verdict'], 'not evaluable' if excluded else 'not established')
                for model in data['models']:
                    self.assertEqual(model['pass_at_1'], 1 if excluded else 2 / 3)

    def test_unrun_manifest_forms_and_missing_results_fail_trap(self):
        with TemporaryDirectory() as directory:
            paths = write_runs(directory, make_runs({42: [True] * 8}, {42: [False] * 8}, {}))
            for seeds, stop, expected_rate in (([], None, None),
                                               ([42], 'error_requires_inspection', None),
                                               ([42], None, 0.0)):
                with self.subTest(seeds=seeds, stop=stop):
                    rows = [dict(type='manifest', suite='assist-mini', task_ids=list(map(str, range(8))),
                                 sampling_seeds=seeds)]
                    if stop:
                        rows.append(dict(type='stop', reason=stop))
                    paths[2].write_text(''.join(json.dumps(row) + '\n' for row in rows))
                    data = self.assert_auditor_agrees(paths)
                    self.assertEqual(data['family_size'], 3)
                    self.assertEqual(data['models'][2]['pass_at_1'], expected_rate)
                    involving_unrun = data['pairs'][1:]
                    arrows = [arrow for arrow in data['ranking'] if 'M3' in (arrow['winner'], arrow['loser'])]
                    if expected_rate is None:
                        self.assertEqual([row['verdict'] for row in involving_unrun], ['not evaluable'] * 2)
                        self.assertEqual([row['p_holm'] for row in involving_unrun], [1, 1])
                        self.assertEqual(arrows, [])
                    else:
                        self.assertEqual([row['retained'] for row in involving_unrun], [8, 8])
                        self.assertEqual([row['verdict'] for row in involving_unrun],
                                         ['significant', 'not established'])
                        self.assertEqual([(arrow['winner'], arrow['loser']) for arrow in arrows], [('M1', 'M3')])

    def test_seed_interval_uses_strict_majority_of_two_repeats(self):
        # Each model has one task: FF, TF, TF across seeds. Strict majority gives
        # rates (0, 0, 0) and no seed variance; pooled rates (0, 1/2, 1/2) overlap.
        runs = make_runs(*({42: [False], 43: [True], 44: [True]},) * 2)
        for run in runs:
            run.attempts.update({('0', seed, 1): False for seed in (42, 43, 44)})
        with TemporaryDirectory() as directory:
            paths = write_runs(directory, runs)
            for data in (load_matrix(paths), audit_matrix(paths)):
                interval = data['pairs'][0]['seed_interval']
                self.assertEqual(interval['seeds'], [42, 43, 44])
                self.assertEqual(interval['status'], 'seed variance not observed')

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
        self.assertEqual(data['models'][0]['n'], 2)
        self.assertIn('| 95% task-cluster bootstrap (seed-averaged mean per-task pass fraction, pass@1) |',
                      self.assert_rendering(data))

    def test_single_seed_pass_at_one_labels_and_pooled_cli_comparison(self):
        for equal in (True, False):
            with self.subTest(equal_attempt_counts=equal), TemporaryDirectory() as directory:
                runs = make_runs({42: [True, True, False, True]}, {42: [False, True, False, True]})
                repeats = {('1', 42, 1): False}
                if equal:
                    repeats.update({('0', 42, 1): True, ('2', 42, 1): False, ('3', 42, 1): True})
                runs[0].attempts.update(repeats)
                paths = write_runs(directory, runs)
                data = self.assert_auditor_agrees(paths)
                repeated, single = data['models']
                self.assertEqual((repeated['pass_at_1'], repeated['n']), (0.625, 4))
                self.assertEqual((single['pass_at_1'], single['n']), (0.5, 4))
                self.assertEqual(repeated['method'],
                                 '95% task-cluster bootstrap, mean per-task pass fraction (pass@1)')
                self.assertEqual(single['method'], '95% Wilson (pass@1)')
                for model in data['models']:
                    self.assertIn(f"| {model['method']} |", self.assert_rendering(data))
                report = json.loads(subprocess.check_output([
                    sys.executable, '-B', '-m', 'bench', 'report', paths[0], '--format', 'json']))
                # With unequal counts the mixed task contributes two of five pooled attempts.
                self.assertEqual(report['pass_at_1_with_exclusions'], 0.625 if equal else 3 / 5)

    def test_correlated_repeats_keep_task_bootstrap_width(self):
        from bench.reporting import wilson_95_bounds
        from bench.stats import summarize_seeds

        run, = make_runs({42: [True] * 8 + [False] * 8})
        baseline = summarize_seeds([
            dict(type='result', task=task, sampling_seed=seed, score=dict(functional_pass=outcome))
            for (task, seed, _), outcome in run.attempts.items()
        ])['bootstrap_ci']
        for (task, seed, _), outcome in list(run.attempts.items()):
            for repeat in range(1, 8):
                run.attempts[task, seed, repeat] = outcome
        low, high = model_summary(run)['ci']
        pooled_low, pooled_high = wilson_95_bounds(64, 128)
        self.assertEqual((low, high), tuple(baseline))
        self.assertGreater(high - low, pooled_high - pooled_low)

    def test_multi_seed_time_budget_and_unrecorded_failures_feed_both_estimators(self):
        with TemporaryDirectory() as directory:
            paths = write_runs(directory, make_runs(*({42: [True] * 3, 43: [True] * 3},) * 2))
            for i, path in enumerate(paths):
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                rows = [row for row in rows if row.get('task') != '2']
                rows = rows[:-1]
                for task_seed in (42, 43):
                    rows.append(dict(type='result', task='2', repeat=0, request={'seed': task_seed},
                                     error='synthetic transport failure',
                                     score=dict(status='infra_error', functional_pass=False, strict_pass=False)))
                if i == 0:
                    rows.append(dict(type='stop', reason='time_budget'))
                path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
            data = self.assert_auditor_agrees(paths)
        for model in data['models']:
            self.assertEqual(model['n'], 2)
            self.assertEqual(model['pass_at_1'], (1 + 0.5) / 2)
        text = self.assert_rendering(data)
        self.assertIn('- M1: 1 time_budget_failures; scored FAIL in pass@1.', text)
        self.assertIn('- M2: 1 unrecorded; scored FAIL in pass@1.', text)

    def test_two_model_explicit_empty_seed_list_does_not_create_planned_attempts(self):
        with TemporaryDirectory() as directory:
            paths = write_runs(directory, make_runs({42: [True]}, {}))
            paths[1].write_text(json.dumps(dict(type='manifest', model='empty',
                                               task_ids=['0'], sampling_seeds=[])) + '\n')
            data = self.assert_auditor_agrees(paths)
        self.assertEqual(data['family_size'], 1)
        self.assertIsNone(data['models'][1]['pass_at_1'])
        self.assertEqual(data['pairs'][0]['verdict'], 'not evaluable')
        self.assertEqual(data['pairs'][0]['p_holm'], 1)

    def test_auditor_and_manual_three_pair_single_term_tails(self):
        with TemporaryDirectory() as directory:
            paths = write_runs(directory, make_runs({42: [True] * 10},
                                                    {42: [False] * 10},
                                                    {42: [True] * 3 + [False] * 7}))
            data = self.assert_auditor_agrees(paths)
        # 2 * C(d,0) / 2**d for d=10, 7, 3 respectively; Holm multiplies by 3, 2, 1.
        expected = [(10, 0, 2/1024, 6/1024), (7, 0, 2/128, 4/128), (0, 3, 2/8, 2/8)]
        for row, values in zip(data['pairs'], expected, strict=True):
            self.assertEqual(tuple(row[key] for key in ('b', 'c', 'p', 'p_holm')), values)

    def test_auditor_and_manual_three_pair_binomial_values(self):
        # First family: AB has p=2/128, AC has p=2*(1+10)/1024, BC has
        # p=min(1, 2*(1+3)/8)=1. Holm starts at 3*2/128=0.046875,
        # carries it over 2*22/1024=0.04296875, then ends at 1*1=1.
        a = [True] * 9 + [False]
        b = [False] * 7 + [True] * 2 + [False]
        c = [False] * 9 + [True]
        # Second family: AB and AC both have p=2*(1+10+45)/1024=0.109375.
        # Holm starts at 3*0.109375=0.328125, carries it over 2*0.109375,
        # then ends at 1*1=1 for BC (no discordances).
        left = [True] * 8 + [False] * 2
        right = [False] * 8 + [True] * 2
        # Third family: all pairs have no discordances (p=1). Holm caps
        # 3*1 and 2*1 at 1 and ends at 1*1=1.
        for models, expected in [
            ((a, b, c), [(7, 0, 0.015625, 0.046875), (9, 1, 0.021484375, 0.046875), (2, 1, 1, 1)]),
            ((left, right, right), [(8, 2, 0.109375, 0.328125), (8, 2, 0.109375, 0.328125), (0, 0, 1, 1)]),
            ((left, left, left), [(0, 0, 1, 1), (0, 0, 1, 1), (0, 0, 1, 1)]),
        ]:
            with self.subTest(expected=expected), TemporaryDirectory() as directory:
                paths = write_runs(directory, make_runs(*({42: model} for model in models)))
                for data in (load_matrix(paths), audit_matrix(paths)):
                    actual = [tuple(row[key] for key in ('b', 'c', 'p', 'p_holm')) for row in data['pairs']]
                    self.assertEqual(actual, expected)

    def test_legacy_cli_byte_goldens_from_origin_main(self):
        root = Path(__file__).resolve().parents[1]
        with TemporaryDirectory() as directory:
            for name, actual in legacy_outputs(root, Path(directory)).items():
                with self.subTest(name=name):
                    expected = (FIXTURES.parent.parent / 'legacy_cli_golden' / name).read_bytes()
                    if name in ('report.json', 'expanded.json'):
                        lines = []
                        for line in actual.splitlines(keepends=True):
                            field = line.lstrip()
                            if field == b'"total_task_s_total": null,\n':
                                lines[-1] = lines[-1].removesuffix(b',\n') + b'\n'
                            elif field not in (b'"median_total_task_s": null,\n',
                                               b'"attempts_with_total_task": 0\n'):
                                lines.append(line)
                        actual = b''.join(lines)
                    self.assertEqual(actual, expected.replace(b'@RAW@', os.fsencode(FIXTURES.resolve())))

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
        self.assert_rendering(payload, text)
        self.assert_pair_cells(row, text)
        multi = matrix(make_runs({42: [True] * 20, 43: [True] * 19 + [False],
                                  44: [True] * 18 + [False] * 2},
                                 {42: [False] * 20, 43: [True] + [False] * 19,
                                  44: [True] * 2 + [False] * 18}))
        self.assert_pair_cells(multi['pairs'][0], self.assert_rendering(multi))
        self.assertEqual(_number(0.0019531250000000004), '0.00195313')
        for model in payload['models']:
            low, high = model['ci']
            self.assertIn(f"{model['pass_at_1']:.4f} [{low:.4f}; {high:.4f}]", text)

    def assert_pair_cells(self, row, text):
        ids = [row['model_a'], row['model_b']]
        self.assertNotIn('a', row)
        self.assertNotIn('b_model', row)
        numbers = [_number(row[key]) for key in ('sampling_seed', 'retained', 'dropped',
                                                'b', 'c', 'p', 'p_holm', 'delta_pp')]
        prefix = '| ' + ' | '.join([*ids, row['analysis'], *numbers]) + ' | '
        line, = [line for line in text.splitlines() if line.startswith(prefix)]
        self.assertTrue(line.endswith(f" | {row['seed_interval']['status']} |"))
        mde = 'unreachable' if row['mde_unreachable'] else _number(row['observed_mde_pp'])
        holm = 'unreachable' if row['mde_holm_unreachable'] else _number(row['observed_mde_holm_pp'])
        self.assertIn('| ' + ' | '.join([*ids, _number(row['retained']),
                                         _number(row['discordance']), mde, holm]) + ' |', text)

    def test_cli_family_size_explicit_implicit_and_mismatch(self):
        paths = sorted(FIXTURES.glob('*/full-assist-mini.jsonl'))
        command = [sys.executable, '-B', '-m', 'bench', 'report-matrix', *paths]
        mismatch = subprocess.run(command + ['--family-size', '3'], capture_output=True)
        self.assertEqual(mismatch.returncode, 2)
        self.assertIn(b'--family-size 3 does not match the unordered pair count of 1', mismatch.stderr)
        for flags, source in [([], 'implicit'), (['--family-size', '1'], 'explicit')]:
            with self.subTest(source=source):
                result = subprocess.run(command + flags + ['--format', 'json'], capture_output=True, check=True)
                data = json.loads(result.stdout)
                self.assertEqual((data['family_size'], data['family_size_source']), (1, source))
                self.assertIn(f'Holm family: 1 pairs ({source}).', self.assert_rendering(data))
                self.assertEqual(result.stderr, (
                    b'note: Holm family size is 1 (implicit, from the supplied files); '
                    b'use --family-size to check the planned size\n' if not flags else b''))

    def test_path_like_model_names_publish_only_basename(self):
        with TemporaryDirectory() as directory:
            names = ('private-dir/model-a.gguf', r'private-dir\model-b.gguf',
                     r'\\srv\share\m.gguf', r'C:\private-dir\model-c.gguf')
            paths = write_runs(directory, make_runs(*({42: [True]} for _ in names)))
            for path, name in zip(paths, names, strict=True):
                manifest, *results = path.read_text().splitlines()
                path.write_text('\n'.join([json.dumps(dict(json.loads(manifest), model=name)), *results]) + '\n')
            data = load_matrix(paths)
        expected = ['model-a.gguf', 'model-b.gguf', 'm.gguf', 'model-c.gguf']
        published = [model['model'] for model in data['models']]
        self.assertEqual(published, expected)
        text = self.assert_rendering(data)
        for i, name in enumerate(expected, 1):
            self.assertIn(f'| M{i} | {name} |', text)
        serialized = json.dumps(published)
        model_table = text.split('## Pass@1', 1)[1].split('## ', 1)[0]
        for part in ('private-dir', 'srv', 'share'):
            self.assertNotIn(part, serialized)
            self.assertNotIn(part, model_table)

    def test_unc_share_roots_publish_only_run_labels(self):
        names = ('\\\\privateSrv\\uncRootShare\\', r'\\privateSrv\uncRootShare',
                 '//privateSrv/uncRootShare/', r'\\privateSrv/uncRootShare')
        self.assert_published_model_names(names, [None] * len(names),
                                          forbidden=('privateSrv', 'uncRootShare'))

    def assert_published_model_names(self, names, expected, *, forbidden=()):
        with TemporaryDirectory() as directory:
            paths = write_runs(directory, make_runs(*({42: [True]} for _ in names)))
            for path, name in zip(paths, names, strict=True):
                manifest, *results = path.read_text().splitlines()
                path.write_text('\n'.join([json.dumps(dict(json.loads(manifest), model=name)), *results]) + '\n')
            data = load_matrix(paths)
            expected = [name if name is not None else path.name
                        for name, path in zip(expected, paths, strict=True)]
        with self.subTest(format='JSON'):
            self.assertEqual([model['model'] for model in data['models']], expected)
            for part in forbidden:
                self.assertNotIn(part, json.dumps(data))
        with self.subTest(format='Markdown'):
            text = markdown_report(data)
            for i, name in enumerate(expected, 1):
                self.assertIn(f'| M{i} | {name} |', text)
            for part in forbidden:
                self.assertNotIn(part, text)

    def test_trailing_separator_model_name_collision(self):
        self.assert_published_model_names(['a/foo/', 'b/foo'], ['foo', 'foo (2)'])

    def test_model_name_falls_back_to_run_label(self):
        self.assert_published_model_names(['a/..', '/', 'C:\\', '..', 'a/.'], [None] * 5)

    def test_windows_drive_prefix_is_removed_from_model_name(self):
        self.assert_published_model_names(['C:secret', r'C:\dir\model.gguf'], ['secret', 'model.gguf'])

    def test_model_basename_collision_distinguishes_only_different_models(self):
        self.assert_published_model_names(['a/foo', 'b/foo', 'a/foo', 'c/foo', 'foo (2)'],
                                          ['foo', 'foo (3)', 'foo', 'foo (4)', 'foo (2)'])

    def test_model_basename_collision_is_order_independent(self):
        labels = {'a/foo': 'foo', 'a/foo/': 'foo (3)', 'b/foo': 'foo (4)', 'foo (2)': 'foo (2)'}
        for names in permutations(labels):
            with self.subTest(names=names):
                self.assert_published_model_names(names, [labels[name] for name in names])

    def test_model_name_backslashes_are_always_separators(self):
        literal = '\u043c\u043e\u0434\\\u0435\u043b\u044c'
        self.assert_published_model_names([literal, r'C:\dir\model.gguf', r'a\b/c'],
                                          [literal.rsplit('\\', 1)[1], 'model.gguf', 'c'])

    def test_plain_model_name_stays_unchanged_with_path_collision(self):
        self.assert_published_model_names(['private/plain', 'plain'], ['plain (2)', 'plain'])

    def test_model_name_scan_stops_at_first_model_key(self):
        runs = make_runs({42: [True]}, {42: [False]})
        with TemporaryDirectory() as directory:
            paths = write_runs(directory, runs)
            paths[0].write_text('\n{"type": "manifest", "model": "first"}\ninvalid later line\n')
            paths[1].write_text('{"type": "manifest"}\n{"model": "fallback"}\ninvalid later line\n')
            by_path = dict(zip(paths, runs))
            with patch('bench.report_matrix.read_run', side_effect=lambda path, **_: by_path[path]):
                data = load_matrix(paths)
        self.assertEqual([model['model'] for model in data['models']], ['first', 'fallback'])

    def test_cli_without_claim_seed_exits_two_without_traceback(self):
        with TemporaryDirectory() as directory:
            paths = write_runs(directory, make_runs({}, {}))
            result = subprocess.run([sys.executable, '-B', '-m', 'bench', 'report-matrix', *paths],
                                    capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn('no sampling seed found in the supplied runs; cannot select a claim seed', result.stderr)
        self.assertNotIn('Traceback', result.stderr)

    def test_cli_errors_cleanly_and_preserves_input_on_output_collision(self):
        with TemporaryDirectory() as directory:
            paths = write_runs(directory, make_runs({42: [True]}, {42: [False]}))
            before = paths[0].read_bytes()
            command = [sys.executable, '-B', '-m', 'bench', 'report-matrix']
            for args, message in [
                ([*paths, '--primary-seed', '999'], b'is not a sampling seed of any run'),
                (paths[:1], b'requires at least two JSONL files'),
                ([*paths, '--output', paths[0]], b'--output must differ from the result files'),
            ]:
                with self.subTest(args=args):
                    result = subprocess.run(command + args, capture_output=True)
                    self.assertEqual(result.returncode, 2)
                    self.assertIn(message, result.stderr)
                    self.assertNotIn(b'Traceback', result.stderr)
            self.assertEqual(paths[0].read_bytes(), before)

    def test_cli_ignores_shadow_scripts_package(self):
        root = Path(__file__).resolve().parents[1]
        paths = sorted(FIXTURES.resolve().glob('*/full-assist-mini.jsonl'))
        with TemporaryDirectory() as directory:
            shadow = Path(directory) / 'scripts'
            shadow.mkdir()
            (shadow / '__init__.py').write_text('raise RuntimeError("shadow scripts imported")\n')
            result = subprocess.run([sys.executable, '-B', '-m', 'bench', 'report-matrix',
                                     *paths, '--format', 'json'], cwd=root,
                                    env=dict(os.environ, PYTHONPATH=directory),
                                    capture_output=True, check=True)
        self.assertGreater(json.loads(result.stdout)['pairs'][0]['retained'], 0)

    def test_cli_from_other_cwd_uses_unique_basenames_and_redacts_warning_paths(self):
        root = Path(__file__).resolve().parents[1]
        with TemporaryDirectory(prefix='private-matrix-path-') as directory:
            paths = []
            for subdir, outcomes in [('private-one', [True]), ('private-two', [False, True])]:
                folder = Path(directory) / subdir
                folder.mkdir()
                path, = write_runs(folder, make_runs({42: outcomes}))
                paths.append(path)
            command = [sys.executable, '-B', '-m', 'bench', 'report-matrix',
                       paths[0], paths[1].relative_to(directory)]
            options = dict(cwd=directory, env=dict(os.environ, PYTHONPATH=str(root)), capture_output=True, check=True)
            payload = subprocess.run(command + ['--format', 'json'], **options).stdout.decode()
            data = json.loads(payload)
            text = subprocess.run(command, **options).stdout.decode()
            self.assertEqual([model['file'] for model in data['models']], ['0.jsonl', '0.jsonl (2)'])
            warning = '0.jsonl and 0.jsonl (2) planned different task sets'
            self.assertTrue(any(warning in item for item in data['warnings']))
            self.assertIn(f'- {warning}', self.assert_rendering(data, text))
            for report in (payload, text):
                for fragment in (directory, 'private-one', 'private-two', '/0.jsonl'):
                    self.assertNotIn(fragment, report)
