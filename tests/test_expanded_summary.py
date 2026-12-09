import importlib.util
import json
import pathlib
import tempfile
import unittest
from unittest.mock import patch

from bench import bfcl, humanevalplus
from bench.status import Status

path = pathlib.Path(__file__).resolve().parents[1] / 'scripts' / 'summarize_expanded.py'
spec = importlib.util.spec_from_file_location('expanded_summary', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

class CoverageTests(unittest.TestCase):
    def test_complete_resumed_parts_are_order_independent(self):
        module.validate_coverage([{'task': 'b'}, {'task': 'a'}], ['a', 'b'])

    def test_duplicate_rejected(self):
        with self.assertRaises(ValueError):
            module.validate_coverage([{'task': 'a'}, {'task': 'a'}], ['a', 'b'])

    def test_missing_rejected(self):
        with self.assertRaises(ValueError):
            module.validate_coverage([{'task': 'a'}], ['a', 'b'])

    def test_transport_error_rejected(self):
        with self.assertRaises(ValueError):
            module.validate_coverage([{'task': 'a', 'error': 'interrupted'}], ['a'])

    def test_audit_rejects_mixed_humanevalplus_protocols_and_accepts_historical_v2(self):
        tasks = [{'id': 'HumanEval/0', 'messages': [],
                  'source': {'base_input': [[]], 'plus_input': []}}]
        models = ('first', 'second')
        v2 = 'humanevalplus-full-inputs-chat-differential-v2'
        profile = {'temperature': 0, 'seed': 42, 'max_tokens': 2048,
                   'chat_template_kwargs': {'enable_thinking': False}}
        header = {'type': 'manifest', 'seed': 42, 'repeat': 1, 'profile': profile,
                  'runtime_manifest': {'model_file': 'fixture.gguf'}, 'git_commit': 'fixture',
                  'source_sha256': 'fixture', 'timeout': 10}
        bfcl_tasks = [{'id': category, 'category': category, 'messages': []}
                      for category in ('simple_python', 'multiple', 'irrelevance')]
        suites = {'humanevalplus': tasks, 'bfcl': bfcl_tasks}
        with (tempfile.TemporaryDirectory() as directory,
              patch.object(module, 'MODELS', models),
              patch.object(module, 'SUITES', {suite: len(group) for suite, group in suites.items()}),
              patch.object(module, 'load_suite', side_effect=suites.__getitem__)):
            root = pathlib.Path(directory)

            def write(path, protocol, rows):
                path.write_text('\n'.join(map(json.dumps, [dict(header, protocol=protocol), *rows])) + '\n')

            for model in models:
                (root / model).mkdir()
                for suite, group in suites.items():
                    rows = [{'type': 'result', 'task': task['id'], 'repeat': 0,
                             'request': module.build_body(model, task, profile), 'wall_s': 1,
                             'response': {'model': 'fixture.gguf', 'timings': {'predicted_per_second': 1}},
                             'score': {'functional_pass': True, 'strict_pass': True, 'input_cases': 1}}
                            for task in group]
                    write(root / model / f'full-{suite}.jsonl', v2 if suite == 'humanevalplus' else bfcl.PROTOCOL,
                          rows)
            resumed = root / 'first' / 'full-humanevalplus-resumed.jsonl'
            write(resumed, v2, [])
            report = module.audit(root)
            self.assertEqual(report['models']['first']['suites']['humanevalplus']['attempted'], 1)

            write(resumed, humanevalplus.PROTOCOL, [])
            with self.assertRaisesRegex(AssertionError, 'first.*mixed HumanEval\\+ protocols'):
                module.audit(root)
            write(resumed, v2, [])

            second = root / 'second' / 'full-humanevalplus.jsonl'
            _, *rows = map(json.loads, second.read_text().splitlines())
            write(second, humanevalplus.PROTOCOL, rows)
            with self.assertRaisesRegex(ValueError, 'different HumanEval\\+ protocols'):
                module.audit(root)

    def test_audit_counts_statuses_per_model_suite_and_category(self):
        fixture_suites = {
            'humanevalplus': [
                {'id': 'HumanEval/163', 'messages': [], 'source': {'base_input': [[1]], 'plus_input': []}},
                {'id': 'HumanEval/0', 'messages': [], 'source': {'base_input': [[1]], 'plus_input': []}},
            ],
            'bfcl': [{'id': cat, 'messages': [], 'category': cat}
                     for cat in ('simple_python', 'multiple', 'irrelevance')],
            'assist-mini': [{'id': 'assist-mini/0', 'messages': [], 'category': 'fixture'}],
        }
        models = ('fixture-a', 'fixture-b')
        profile = {'temperature': 0, 'seed': 42, 'max_tokens': 2048,
                   'chat_template_kwargs': {'enable_thinking': False}}
        manifest = {'type': 'manifest', 'seed': 42, 'repeat': 1, 'profile': profile,
                    'runtime_manifest': {'model_file': 'fixture.gguf'}, 'git_commit': 'fixture',
                    'source_sha256': 'fixture', 'protocol': 'fixture', 'timeout': 10}
        legacy_protocol = 'bfcl-native-tool-calls-exact-alternatives-v1'
        protocols = {'fixture-a': legacy_protocol, 'fixture-b': bfcl.PROTOCOL}
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            for name in models:
                (root / name).mkdir()
                for suite, tasks in fixture_suites.items():
                    rows = [dict(manifest, protocol=protocols[name]) if suite == 'bfcl' else manifest]
                    for task in tasks:
                        score = {'functional_pass': True, 'strict_pass': True}
                        row = {'type': 'result', 'task': task['id'], 'repeat': 0, 'finish_reason': 'stop',
                               'request': module.build_body(name, task, profile), 'wall_s': 1,
                               'response': {'model': 'fixture.gguf', 'timings': {'predicted_per_second': 10}},
                               'score': score}
                        if suite == 'humanevalplus':
                            score['input_cases'] = 1
                        if task['id'] == 'HumanEval/163' and name == 'fixture-a':
                            score.update(functional_pass=False, strict_pass=False, status='unknown',
                                         execution={'returncode': 137, 'timeout': False, 'wall_s': 1})
                        if task['id'] == 'HumanEval/0' and name == 'fixture-b':
                            row['error'] = 'private transport details'
                            row['score'] = {'functional_pass': False, 'strict_pass': False,
                                            'status': 'infra_error'}
                        if task['id'] == 'HumanEval/0' and name == 'fixture-a':
                            score.update(functional_pass=False, strict_pass=False)
                            score['execution'] = {'returncode': 137, 'timeout': False,
                                                  'wall_s': 60.0352}
                        rows.append(row)
                    path = root / name / f'full-{suite}.jsonl'
                    path.write_text('\n'.join(map(json.dumps, rows)) + '\n')
            with (patch.object(module, 'MODELS', models),
                  patch.object(module, 'SUITES', {suite: len(tasks) for suite, tasks in fixture_suites.items()}),
                  patch.object(module, 'load_suite', side_effect=fixture_suites.__getitem__)):
                with self.assertRaisesRegex(ValueError, 'Transport errors'):
                    module.audit(root)
                rows = (root / 'fixture-b' / 'full-humanevalplus.jsonl').read_text().splitlines()
                fixed = [json.loads(line) for line in rows]
                fixed[-1].pop('error')
                fixed[-1]['score'] = {'functional_pass': True, 'strict_pass': True, 'input_cases': 1}
                (root / 'fixture-b' / 'full-humanevalplus.jsonl').write_text(
                    '\n'.join(map(json.dumps, fixed)) + '\n')

                original_path = root / 'fixture-a' / 'full-bfcl.jsonl'
                resumed_path = root / 'fixture-a' / 'full-bfcl-resumed.jsonl'
                header, first, *remaining = map(json.loads, original_path.read_text().splitlines())
                original_path.write_text('\n'.join(map(json.dumps, [header, first])) + '\n')
                resumed_path.write_text('\n'.join(map(json.dumps, [header, *remaining])) + '\n')
                # Adapted and official-AST verdicts must not sit side by side.
                with self.assertRaisesRegex(ValueError, 'different BFCL protocols'):
                    module.audit(root)
                beta_path = root / 'fixture-b' / 'full-bfcl.jsonl'
                beta_rows = [json.loads(line) for line in beta_path.read_text().splitlines()]
                beta_rows[0]['protocol'] = legacy_protocol
                beta_path.write_text('\n'.join(map(json.dumps, beta_rows)) + '\n')
                report = module.audit(root)
                for name in models:
                    self.assertEqual(report['models'][name]['bfcl_protocol'], legacy_protocol)
                self.assertEqual(report['protocol'], 'adapted public/synthetic; not official leaderboard scores')

                mixed_header = dict(header, protocol=bfcl.PROTOCOL)
                resumed_path.write_text('\n'.join(map(json.dumps, [mixed_header, *remaining])) + '\n')
                with self.assertRaisesRegex(AssertionError, 'fixture-a.*BFCL protocol'):
                    module.audit(root)

                historical_ast = 'bfcl-native-tool-calls-ast-v2'
                header['protocol'] = historical_ast
                original_path.write_text('\n'.join(map(json.dumps, [header, first])) + '\n')
                resumed_path.write_text('\n'.join(map(json.dumps, [header, *remaining])) + '\n')
                beta_rows[0]['protocol'] = bfcl.PROTOCOL
                beta_path.write_text('\n'.join(map(json.dumps, beta_rows)) + '\n')
                with self.assertRaisesRegex(ValueError, 'different BFCL protocols'):
                    module.audit(root)
                beta_rows[0]['protocol'] = historical_ast
                beta_path.write_text('\n'.join(map(json.dumps, beta_rows)) + '\n')
                historical_report = module.audit(root)
                self.assertEqual(historical_report['protocol'], module.BFCL_AST_LABEL)
                for name in models:
                    self.assertEqual(historical_report['models'][name]['bfcl_protocol'], historical_ast)

        self.assertNotIn('private transport details', json.dumps(report))
        for model in report['models'].values():
            for metrics in model['suites'].values():
                self.assertEqual(sum(metrics[status] for status in Status), metrics['attempted'])
                for category in metrics['categories'].values():
                    self.assertEqual(sum(category[status] for status in Status), category['attempted'])
        plus = report['models']['fixture-a']['suites']['humanevalplus']
        # Recorded `unknown` is kept; a legacy HumanEval+ kill at the fixed 60 s CPU
        # limit is attributed to the CPU limit.
        self.assertEqual(plus['failed_task_statuses'], {'HumanEval/163': 'unknown', 'HumanEval/0': 'timeout_cpu'})
        self.assertEqual([e['status'] for e in plus['resource_limit_exits']], ['unknown', 'timeout_cpu'])
        self.assertEqual(plus['resource_limit_exits'][0]['returncode'], 137)
        self.assertEqual(plus['transport_or_runner_errors'], 0)
        self.assertEqual(plus['pass_at_1_denominator_with_exclusions'], 1)
        self.assertEqual(plus['pass_at_1_with_exclusions'], 0)
        self.assertEqual(plus['pass_at_1_without_exclusions'], 0)
        self.assertEqual(plus['median_decode_tokens_s'], 10)
