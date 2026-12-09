import contextlib
import io
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from bench.__main__ import main
from bench.aggregate_comparison import distribution, main as aggregate, summarize
class AggregateTests(unittest.TestCase):
 def test_no_raw_export(self):
  r={'task':'code_test','wall_s':1,'request':{'secret':'PRIVATE'},'response':{'content':'PRIVATE'},'score':{'functional_pass':True,'strict_pass':False}}
  s=summarize([r]);self.assertNotIn('PRIVATE',str(s));self.assertEqual(s['coding']['functional'],1);self.assertEqual(s['coding']['strict'],0)
 def test_duplicates_rejected(self):
  with self.assertRaises(ValueError):summarize([{'task':'code_test'}]*2)
 def test_finite(self):self.assertEqual(distribution([None,float('nan'),2,4])['median'],3)


class SamplingAggregateTests(unittest.TestCase):
    def test_aggregation_keeps_distinct_sampling_seeds_and_repeats(self):
        rows = [
            {'task': 'code_test', 'sampling_seed': 1, 'repeat': 0},
            {'task': 'code_test', 'sampling_seed': 2, 'repeat': 0},
            {'task': 'code_test', 'sampling_seed': 2, 'repeat': 1},
        ]
        self.assertEqual(summarize(rows)['coding']['attempted'], 3)
        with self.assertRaisesRegex(ValueError, 'Duplicate attempt'):
            summarize([*rows, rows[-1]])

    def test_old_temperature_zero_jsonl_reports_and_aggregates(self):
        fixture = (
            '{"type":"manifest","seed":42,"repeat":1,"profile":{"temperature":0,"seed":42}}\n'
            '{"type":"result","task":"code_test","repeat":0,"wall_s":1,'
            '"request":{"temperature":0,"seed":42},"score":{"functional_pass":true,"strict_pass":true}}\n'
            '{"type":"result","task":"HumanEval/0","repeat":0,"wall_s":2,'
            '"request":{"temperature":0,"seed":42},"score":{"functional_pass":false,"strict_pass":false}}\n'
        )
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / 'old.jsonl'
            path.write_text(fixture)
            stdout = io.StringIO()
            with patch('sys.argv', ['bench', 'report', str(path)]), contextlib.redirect_stdout(stdout):
                main()
            report = json.loads(stdout.getvalue())
            _, *rows = map(json.loads, path.read_text().splitlines())
        summary = summarize(rows)
        self.assertEqual((report['attempted'], report['functional'], report['strict']), (2, 1, 1))
        self.assertEqual((summary['coding']['attempted'], summary['coding']['functional']), (1, 1))
        self.assertEqual((summary['humaneval']['attempted'], summary['humaneval']['functional']), (1, 0))
        with self.assertRaises(ValueError):
            summarize([*rows, {**rows[0], 'sampling_seed': 42}])

    def test_direct_script_exports_synthetic_comparison(self):
        manifest = {
            'type': 'manifest', 'seed': 42, 'profile': {'temperature': 0},
            'source_sha256': 'synthetic', 'timeout': 120,
        }
        suites = {
            'custom': [('code_', 9), ('agent_', 10)],
            'humaneval': [('HumanEval/', 10)],
        }
        script = pathlib.Path(__file__).resolve().parents[1] / 'bench' / 'aggregate_comparison.py'
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            output = root / 'aggregate.json'
            for model in ('qwen35', 'devstral', 'glm', 'laguna', 'twil'):
                model_dir = root / f'{model}-english'
                model_dir.mkdir()
                for suite, groups in suites.items():
                    rows = [manifest] + [
                        {'type': 'result', 'task': f'{prefix}{i}'}
                        for prefix, count in groups for i in range(count)
                    ]
                    (model_dir / f'{suite}.jsonl').write_text('\n'.join(map(json.dumps, rows)))
            completed = subprocess.run(
                [sys.executable, '-I', '-B', str(script), '--input-root', str(root),
                 '--output', str(output)],
                cwd=root, capture_output=True, text=True, timeout=15,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            result = json.loads(output.read_text())
        self.assertEqual(len(result['models']), 5)
        self.assertEqual(result['models']['qwen35-english']['metrics']['humaneval']['attempted'], 10)

    def test_matched_comparison_validates_and_exports_effective_sampling_seed(self):
        manifest = {
            'type': 'manifest', 'seed': 42, 'repeat': 1, 'profile': {'temperature': 0},
            'source_sha256': 'synthetic', 'timeout': 120,
        }
        humaneval = [{'type': 'result', 'task': f'HumanEval/{i}'} for i in range(10)]
        custom = [
            {'type': 'result', 'task': f'{prefix}{i}'}
            for prefix, count in (('code_', 9), ('agent_', 10)) for i in range(count)
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            output = root / 'aggregate.json'
            for model in ('qwen35', 'devstral', 'glm', 'laguna', 'twil'):
                model_dir = root / f'{model}-english'
                model_dir.mkdir()
                (model_dir / 'custom.jsonl').write_text(
                    '\n'.join(map(json.dumps, [manifest, *custom]))
                )
                (model_dir / 'humaneval.jsonl').write_text(
                    '\n'.join(map(json.dumps, [manifest, *humaneval]))
                )
            trace = model_dir / 'humaneval.jsonl'
            argv = ['aggregate', '--input-root', str(root), '--output', str(output)]
            with patch('sys.argv', argv):
                trace.write_text('\n'.join(map(json.dumps, [
                    {**manifest, 'selection_seed': 42, 'sampling_seeds': [42]}, *humaneval,
                ])))
                aggregate()
                self.assertEqual(json.loads(output.read_text())['repeats'], 1)
                for changed_manifest, results, error in (
                    ({**manifest, 'sampling_seeds': [43]}, humaneval, 'mismatch'),
                    ({**manifest, 'sampling_seeds': [42, 43]}, humaneval, 'one sampling seed'),
                    ({**manifest, 'repeat': 2}, humaneval, 'one repeat'),
                    (manifest, [*humaneval[:-1], {**humaneval[0], 'sampling_seed': 43}], 'Duplicate task'),
                ):
                    with self.subTest(manifest=changed_manifest, error=error):
                        output.unlink(missing_ok=True)
                        trace.write_text('\n'.join(map(json.dumps, [changed_manifest, *results])))
                        with self.assertRaisesRegex(ValueError, error):
                            aggregate()
                for trace in root.glob('*-english/*.jsonl'):
                    results = custom if trace.name == 'custom.jsonl' else humaneval
                    trace.write_text('\n'.join(map(json.dumps, [
                        {**manifest, 'sampling_seeds': [99]}, *results,
                    ])))
                aggregate()
                for model in json.loads(output.read_text())['models'].values():
                    self.assertEqual(model['profile']['seed'], 99)
                output.unlink()

            native = root / 'twil-native'
            native.mkdir()
            for suite, results, seed in (('custom', custom, 42), ('humaneval', humaneval, 99)):
                (native / f'{suite}.jsonl').write_text('\n'.join(map(json.dumps, [
                    {**manifest, 'sampling_seeds': [seed]}, *results,
                ])))
            with patch('sys.argv', [*argv, '--include-native']):
                with self.assertRaisesRegex(ValueError, 'Sampling seed mismatch between suites'):
                    aggregate()
