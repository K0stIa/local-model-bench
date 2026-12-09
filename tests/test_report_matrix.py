import inspect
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
                             response={'choices': [{'message': {}}]},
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
                                  r'identical|tie breaker)\b')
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

    def test_fixed_random_arrows_require_significant_comparison(self):
        rng = Random(13)
        saw_override = saw_incomplete_arrow = saw_unevaluable = False
        for trial in range(24):
            seeds = (42, 43, 44) if trial % 2 else (42,)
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
                overlap = row['seed_interval']['status'] == 'overlap'
                significant = raw.verdict == 'significant'
                self.assertEqual((a, b) in arrows or (b, a) in arrows, significant and not overlap)
                saw_override |= significant and overlap
                saw_incomplete_arrow |= significant and not overlap and row['incomplete']
                saw_unevaluable |= row['unevaluable']
            self.assert_rendering(data)
        self.assertTrue(saw_override and saw_incomplete_arrow and saw_unevaluable)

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
                text = self.assert_rendering(data)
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
        self.assertIn('observed gap 0 pp is below the MDE', self.assert_rendering(data))
        for mde, expected in [(10, False), (9, False), (11, True)]:
            with patch('bench.report_matrix._mde_pp', return_value=mde):
                boundary = matrix(make_runs({42: [True] + [False] * 9}, {42: [False] * 10}))
                self.assertEqual('is below the MDE' in self.assert_rendering(boundary), expected)
        for left, right, discordance in [([False] * 4, [False] * 4, '0'),
                                         ([True] * 4, [False] * 4, '1')]:
            with self.subTest(discordance=discordance):
                unreachable = matrix(make_runs({42: left}, {42: right}))
                self.assertTrue(unreachable['pairs'][0]['mde_unreachable'])
                self.assertTrue(unreachable['pairs'][0]['gap_below_mde'])
                text = self.assert_rendering(unreachable)
                self.assertIn(f'| M1 | M2 | 4 | {discordance} | unreachable |', text)
                self.assertIn('MDE is unreachable at the observed discordance', text)
                self.assertIn('NOT evidence of equality', text)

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
        self.assertIn('95% task-cluster bootstrap (seed-averaged)', self.assert_rendering(data))

    def test_single_seed_wilson_methods_and_strict_majority(self):
        runs = make_runs({42: [True, False]}, {42: [False, True]})
        runs[0].attempts.update({('0', 42, 1): False, ('1', 42, 1): False})
        data = matrix(runs)
        repeated, single = data['models']
        self.assertEqual(repeated['pass_at_1'], 0)
        self.assertEqual(single['pass_at_1'], 0.5)
        self.assertEqual(repeated['method'], '95% Wilson over tasks (task outcome = strict majority of repeats)')
        self.assertEqual(single['method'], '95% Wilson')
        for model in data['models']:
            self.assertIn(f"| {model['method']} |", self.assert_rendering(data))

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

    def test_legacy_cli_byte_goldens_from_origin_main(self):
        root = Path(__file__).resolve().parents[1]
        with TemporaryDirectory() as directory:
            for name, actual in legacy_outputs(root, Path(directory)).items():
                with self.subTest(name=name):
                    expected = (FIXTURES.parent.parent / 'legacy_cli_golden' / name).read_bytes()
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
        self.assertIn('| ' + ' | '.join([*ids, _number(row['retained']),
                                         _number(row['discordance']), mde]) + ' |', text)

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

    def test_cli_from_other_cwd_preserves_and_escapes_same_basename_paths(self):
        root = Path(__file__).resolve().parents[1]
        fixture_paths = sorted(FIXTURES.glob('*/full-assist-mini.jsonl'))
        with TemporaryDirectory() as directory:
            raw_paths = ['./one|side/full.jsonl', 'other>side/full.jsonl']
            for label, fixture in zip(raw_paths, fixture_paths, strict=True):
                path = Path(directory) / label
                path.parent.mkdir()
                path.write_bytes(fixture.read_bytes())
            command = [sys.executable, '-B', '-m', 'bench', 'report-matrix', *raw_paths]
            options = dict(cwd=directory, env=dict(os.environ, PYTHONPATH=str(root)), capture_output=True, check=True)
            data = json.loads(subprocess.run(command + ['--format', 'json'], **options).stdout)
            text = subprocess.run(command, **options).stdout.decode()
            self.assertEqual([model['file'] for model in data['models']], raw_paths)
            self.assertIn('./one&#124;side/full.jsonl', self.assert_rendering(data, text))
            self.assertIn('other&gt;side/full.jsonl', text)
