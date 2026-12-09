"""`bench compare` on files written by the real `bench run` code path (mock endpoint, no network)."""
import contextlib
import io
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest
import urllib.error
from unittest.mock import patch

from bench.__main__ import main

ROOT = pathlib.Path(__file__).resolve().parents[1]
ENDPOINT = 'http://127.0.0.1:18081/v1'
PROFILE = ROOT / 'profiles/twil-nonthinking-2048.json'


class CompareRealRunTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = pathlib.Path(temp.name)
        self.runtime = self.directory / 'runtime-manifest.json'
        self.runtime.write_text('{"model_file": "fixture.gguf"}')

    def open_endpoint(self, request, timeout):
        if request == ENDPOINT.removesuffix('/v1') + '/running':
            return io.BytesIO(b'{}')
        if request == ENDPOINT.removesuffix('/v1') + '/slots':
            return io.BytesIO(b'[{"is_processing": false}]')
        return io.BytesIO(
            b'{"model": "fixture.gguf", "timings": {"predicted_per_second": 1},'
            b'"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": ""}}]}'
        )

    def run_bench(self, name, passing, *args, opener=None):
        """Run the real runner; `passing(task_id, seed)` decides each mocked grade."""
        output = self.directory / f'{name}.jsonl'
        seeds = []

        def grade(task, message):
            ok = passing(task['id'], seeds[-1])
            return {'functional_pass': ok, 'strict_pass': ok, 'status': 'pass' if ok else 'wrong_answer'}

        def endpoint(request, timeout):
            if not isinstance(request, str):
                seeds.append(json.loads(request.data)['seed'])
            return (opener or self.open_endpoint)(request, timeout)

        argv = ['bench', 'run', '--endpoint', ENDPOINT, '--model', name, '--suite', 'bfcl',
                '--limit', '6', '--profile', str(PROFILE), '--runtime-manifest', str(self.runtime),
                '--timeout', '180', '--budget', '14400', '--output', str(output), *args]
        with (patch('sys.argv', argv), contextlib.redirect_stdout(io.StringIO()),
              contextlib.redirect_stderr(io.StringIO()),
              patch('bench.client.OPENER.open', side_effect=endpoint),
              patch('bench.__main__._preflight', return_value={}),
              patch('bench.__main__.grade', side_effect=grade)):
            main()
        return output

    def compare(self, *paths):
        proc = subprocess.run([sys.executable, '-B', '-m', 'bench', 'compare', '--json',
                               *map(str, paths)], capture_output=True, text=True, timeout=30, cwd=ROOT)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return json.loads(proc.stdout)

    def test_single_seed_overnight_style_runs(self):
        a = self.run_bench('A', lambda task, seed: True, '--seed', '42')
        b = self.run_bench('B', lambda task, seed: False, '--seed', '42')
        row, = self.compare(a, b)
        self.assertEqual(row['sampling_seed'], 42)
        self.assertEqual((row['b'], row['c'], row['retained'], row['dropped']), (6, 0, 6, 0))
        self.assertEqual((row['p'], row['delta_pp'], row['verdict']), (0.03125, 100, 'significant'))

    def test_multi_seed_runs_report_each_seed_and_the_summaries(self):
        a = self.run_bench('A', lambda task, seed: True, '--sampling-seeds', '7,8')
        b = self.run_bench('B', lambda task, seed: seed == 8, '--sampling-seeds', '7,8')
        rows = {(r['analysis'], r['sampling_seed']): r for r in self.compare(a, b)}
        self.assertEqual(rows.keys(), {('majority', None), ('mean', None), ('seed', 7), ('seed', 8)})
        self.assertEqual((rows['seed', 7]['b'], rows['seed', 8]['b']), (6, 0))
        self.assertEqual(rows['mean', None]['delta_pp'], 50)
        self.assertEqual(rows['mean', None]['verdict'], 'descriptive')

    def test_error_requires_inspection_stop_excludes_the_unrun_attempts(self):
        def failing(request, timeout):
            if isinstance(request, str):
                return self.open_endpoint(request, timeout)
            raise urllib.error.URLError('synthetic transport failure')

        a = self.run_bench('A', lambda task, seed: True)
        b = self.run_bench('B', lambda task, seed: True, opener=failing)
        manifest, failed, stop = map(json.loads, b.read_text().splitlines())
        self.assertEqual(stop['reason'], 'error_requires_inspection')
        row, = self.compare(a, b)
        # The failed attempt and everything after the stop are infrastructure exclusions.
        self.assertEqual((row['retained'], row['dropped'], row['b'], row['c']), (0, 6, 0, 0))
        self.assertTrue(row['incomplete'])


if __name__ == '__main__':
    unittest.main()
