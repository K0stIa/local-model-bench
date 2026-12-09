import contextlib
import hashlib
import io
import itertools
import json
import pathlib
import tempfile
import unittest
import urllib.error
from unittest.mock import patch

from bench.__main__ import main
from scripts import summarize_expanded


ROOT = pathlib.Path(__file__).resolve().parents[1]
ENDPOINT = 'http://127.0.0.1:18081/v1'
CONTROL = ROOT / 'profiles/twil-nonthinking-2048.json'
SAMPLED = ROOT / 'profiles/sampled-t07.json'


class SamplingSeedTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = pathlib.Path(temp.name)
        self.output = self.directory / 'result.jsonl'
        self.runtime = self.directory / 'runtime-manifest.json'
        self.runtime.write_text('{"model_file": "fixture.gguf"}')
        self.requests = []

    def open_endpoint(self, request, timeout):
        if request == ENDPOINT.removesuffix('/v1') + '/running':
            return io.BytesIO(b'{}')
        if request == ENDPOINT.removesuffix('/v1') + '/slots':
            return io.BytesIO(b'[{"is_processing": false}]')
        self.assertEqual(request.full_url, ENDPOINT + '/chat/completions')
        self.requests.append(request.data)
        return io.BytesIO(
            b'{"model": "fixture.gguf", "timings": {"predicted_per_second": 1},'
            b'"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": ""}}]}'
        )

    def invoke(self, *args):
        stdout = io.StringIO()
        with patch('sys.argv', ['bench', *args]), contextlib.redirect_stdout(stdout):
            main()
        return stdout.getvalue()

    def run_benchmark(self, *args, profile=CONTROL, suite='bfcl', limit=20, output=None):
        if output is None:
            output = self.output
        return self.invoke(
            'run', '--endpoint', ENDPOINT, '--model', 'fixture-model', '--suite', suite,
            '--limit', str(limit), '--profile', str(profile), '--runtime-manifest',
            str(self.runtime), '--timeout', '180', '--budget', '14400', '--output',
            str(output), *args,
        )

    def fixture_run(self, *args, **kwargs):
        output = kwargs.get('output', self.output)
        with (
            patch('bench.client.OPENER.open', side_effect=self.open_endpoint),
            patch('bench.__main__._preflight', return_value={}),
            patch('bench.__main__.grade', return_value={
                'functional_pass': False, 'strict_pass': False, 'status': 'wrong_answer',
            }),
        ):
            self.run_benchmark(*args, **kwargs)
        return [json.loads(line) for line in output.read_text().splitlines()]

    def run_request_failure(self, error, elapsed, *, timeout=180, limit=2, output=None):
        output = self.output if output is None else output

        def complete(endpoint, body, effective_timeout):
            self.assertEqual(effective_timeout, min(timeout, 8))
            self.requests.append(body)
            clock.monotonic.return_value = elapsed
            raise error

        with (
            patch('bench.__main__.time') as clock,
            patch('bench.__main__.complete', side_effect=complete),
            patch('bench.__main__.ensure_idle', return_value=['fixture.gguf']),
            patch('bench.__main__._preflight', return_value={}),
        ):
            clock.monotonic.side_effect = itertools.chain(
                [0, 0, 2], iter(lambda: clock.monotonic.return_value, None),
            )
            clock.monotonic.return_value = 2
            self.run_benchmark('--budget', '10', '--timeout', str(timeout), limit=limit, output=output)
        return [json.loads(line) for line in output.read_text().splitlines()]

    def test_mid_request_budget_expiry_scores_interrupted_and_unrun_attempts_fail(self):
        from bench.stats import read_run

        error = urllib.error.URLError(TimeoutError('socket timed out'))
        manifest, result, stop = self.run_request_failure(error, 10)
        self.assertEqual(result['type'], 'result')
        self.assertEqual((result['task'], result['sampling_seed'], result['repeat']),
                         (manifest['task_ids'][0], 42, 0))
        self.assertEqual(result['request'], self.requests[0])
        self.assertEqual(result['loaded_before'], ['fixture.gguf'])
        self.assertEqual((result['wall_s'], result['time']['wall_s']), (8, 8))
        self.assertEqual(result['error'], str(error))
        self.assertEqual(result['score'], {
            'functional_pass': False, 'strict_pass': False, 'status': 'infra_error',
            'budget_interrupted': True,
        })
        report = json.loads(self.invoke('report', str(self.output)))
        self.assertEqual((report['attempted'], report['errors'], report['infra_error']), (1, 1, 1))
        self.assertEqual(stop, {'type': 'stop', 'reason': 'time_budget', 'interrupted': {
            'task': manifest['task_ids'][0], 'sampling_seed': 42, 'repeat': 0,
            'elapsed_s': 10, 'request_timeout_s': 8,
        }})
        run = read_run(self.output)
        self.assertEqual(run.time_budget_failures, 2)
        self.assertEqual(run.attempts, {(task, 42, 0): False for task in manifest['task_ids']})
        peer = self.directory / 'peer.jsonl'
        peer.write_text('\n'.join(map(json.dumps, [manifest, *[
            {'type': 'result', 'task': task, 'sampling_seed': 42, 'repeat': 0,
             'score': {'functional_pass': True, 'status': 'pass'}}
            for task in manifest['task_ids']
        ]])))
        seed_row = next(row for row in json.loads(self.invoke(
            'compare', '--json', str(self.output), str(peer),
        )) if row['analysis'] == 'seed')
        self.assertEqual(seed_row['time_budget_failures'], {'a': 2, 'b': 0})
        self.assertEqual(seed_row['c'], 2)

    def test_budget_interrupted_trace_hits_publication_coverage_then_transport_gate(self):
        trace = self.directory / 'fixture-model' / 'full-bfcl.jsonl'
        for count, rejection in ((2, 'Incomplete or duplicate task coverage'),
                                 (1, 'Transport errors require separate inspection')):
            with self.subTest(count=count):
                self.run_request_failure(TimeoutError('socket timed out'), 10, limit=count, output=trace)
                with (
                    patch.object(summarize_expanded, 'MODELS', ['fixture-model']),
                    patch.object(summarize_expanded, 'SUITES', {'bfcl': count}),
                    self.assertRaisesRegex(ValueError, rejection),
                ):
                    summarize_expanded.audit(self.directory)
                trace.unlink()

    def assert_request_timeout_stops_for_inspection(self, elapsed, timeout):
        from bench.stats import read_run

        manifest, result, stop = self.run_request_failure(
            TimeoutError('request timeout'), elapsed, timeout=timeout,
        )
        self.assertEqual(result['score']['status'], 'infra_error')
        self.assertNotIn('budget_interrupted', result['score'])
        self.assertEqual(result['error'], 'request timeout')
        self.assertEqual(stop, {'type': 'stop', 'reason': 'error_requires_inspection'})
        run = read_run(self.output)
        self.assertEqual(run.time_budget_failures, 0)
        self.assertEqual(run.attempts, {(task, 42, 0): None for task in manifest['task_ids']})

    def test_request_timeout_with_budget_remaining_stops_for_inspection(self):
        self.assert_request_timeout_stops_for_inspection(elapsed=7, timeout=5)

    def test_request_timeout_binding_past_budget_deadline_stops_for_inspection(self):
        self.assert_request_timeout_stops_for_inspection(elapsed=11, timeout=5)

    def test_request_timeout_equal_to_remaining_budget_stops_for_inspection(self):
        self.assert_request_timeout_stops_for_inspection(elapsed=10, timeout=8)

    def test_budget_clipped_socket_timeout_before_deadline_stops_for_inspection(self):
        # The timeout passed to complete can also surface as an earlier socket error.
        self.assert_request_timeout_stops_for_inspection(elapsed=9, timeout=180)

    def test_non_timeout_at_budget_deadline_stops_for_inspection(self):
        _, result, stop = self.run_request_failure(urllib.error.URLError(ConnectionError()), 10)
        self.assertEqual(result['score']['status'], 'infra_error')
        self.assertEqual(stop, {'type': 'stop', 'reason': 'error_requires_inspection'})

    def test_20_cases_send_three_sampling_seeds_with_unique_attempt_keys(self):
        rows = self.fixture_run(
            '--selection-seed', '19', '--sampling-seeds', '1,2,3', '--repeat', '2', profile=SAMPLED,
        )
        manifest, *results = rows
        self.assertEqual(manifest['selection_seed'], 19)
        self.assertEqual(manifest['sampling_seeds'], [1, 2, 3])
        self.assertEqual(manifest['repeat'], 2)
        tasks = manifest['task_ids']
        self.assertEqual(len(set(tasks)), 20)
        self.assertEqual(len(results), 120)
        keys = {(row['task'], row['sampling_seed'], row['repeat']) for row in results}
        self.assertEqual(keys, set(itertools.product(tasks, [1, 2, 3], range(2))))
        self.assertEqual(len({(r['task'], r['sampling_seed']) for r in results if r['repeat'] == 0}), 60)
        self.assertEqual(len(self.requests), len(results))
        for raw, row in zip(self.requests, results, strict=True):
            body = json.loads(raw)
            self.assertEqual(body, row['request'])
            self.assertEqual(body['seed'], row['sampling_seed'])
            self.assertEqual((body['temperature'], body['top_p'], body['top_k']), (0.7, 0.95, 40))

    def test_dry_run_shows_tasks_times_sampling_seeds_times_repeats_without_network_or_output(self):
        with patch('bench.client.OPENER.open', side_effect=AssertionError('Unexpected request')):
            plan = json.loads(self.run_benchmark(
                '--selection-seed', '19', '--sampling-seeds', '3,1,0', '--repeat', '2', '--dry-run',
            ))
            changed_sampling = json.loads(self.run_benchmark(
                '--selection-seed', '19', '--sampling-seeds', '5', '--dry-run',
            ))
            changed_selection = json.loads(self.run_benchmark(
                '--selection-seed', '20', '--sampling-seeds', '3,1,0', '--dry-run',
            ))
        self.assertEqual(len(plan['tasks']), 20)
        self.assertEqual(plan['selection_seed'], 19)
        self.assertEqual(plan['sampling_seeds'], [3, 1, 0])
        self.assertEqual(plan['repeat'], 2)
        self.assertEqual(plan['attempts'], 120)
        self.assertEqual(changed_sampling['tasks'], plan['tasks'])
        self.assertEqual(changed_selection['sampling_seeds'], plan['sampling_seeds'])
        self.assertNotEqual(set(changed_selection['tasks']), set(plan['tasks']))
        self.assertFalse(self.output.exists())

    def test_invalid_sampling_seed_lists_are_rejected_before_running(self):
        for seeds in ('', '1,', ',1', '1,,3', 'a', '1.5', '1, 01'):
            with self.subTest(seeds=seeds), contextlib.redirect_stderr(io.StringIO()) as stderr:
                with self.assertRaises(SystemExit) as error:
                    self.run_benchmark('--sampling-seeds', seeds, '--dry-run')
                self.assertEqual(error.exception.code, 2)
                self.assertIn('argument --sampling-seeds', stderr.getvalue())
        self.assertFalse(self.output.exists())

    def test_same_sampling_seeds_at_temperature_zero_reproduce_request_bytes(self):
        args = ('--selection-seed', '0', '--sampling-seeds', '0,7,11', '--repeat', '2')
        first = self.fixture_run(*args, limit=3)
        first_requests = self.requests[:]
        self.requests.clear()
        second = self.fixture_run(*args, limit=3, output=self.directory / 'rerun.jsonl')
        self.assertEqual(len(first_requests), 18)
        self.assertEqual(first_requests, self.requests)
        self.assertEqual(
            [json.dumps(row['request']).encode() for row in first[1:]],
            [json.dumps(row['request']).encode() for row in second[1:]],
        )
        self.assertEqual({row['request']['seed'] for row in second[1:]}, {0, 7, 11})
        self.assertTrue(all(row['request']['temperature'] == 0 for row in second[1:]))

    def test_legacy_seed_42_matches_origin_main_overnight_task_order_and_request_bytes(self):
        rows = self.fixture_run('--seed', '42', suite='humanevalplus', limit=164)
        task_ids = rows[0]['task_ids']
        self.assertEqual([row['task'] for row in rows[1:]], task_ids)
        self.assertEqual(len(self.requests), 164)
        # Recorded at faad755 and re-checked against origin/main 2f179f5 with the same mocked endpoint and arguments.
        self.assertEqual(
            hashlib.sha256(json.dumps(task_ids).encode()).hexdigest(),
            '0e7df0a9b14e1b7e91974cd89319a8ef9baf6c6c61f71ff7f600701a90806982',
        )
        self.assertEqual(
            hashlib.sha256(b'\n'.join(self.requests)).hexdigest(),
            'd5a4fcbfe5b7a206aef171e23173f85e791415352df23683adfb3cdd7aab4c09',
        )
        self.assertEqual(rows[0]['seed'], 42)
        self.assertEqual(rows[0]['selection_seed'], 42)
        self.assertEqual(rows[0]['sampling_seeds'], [42])
        self.assertEqual({row['sampling_seed'] for row in rows[1:]}, {42})
        self.assertEqual(json.loads(self.invoke('report', str(self.output)))['attempted'], 164)

    def test_seed_defaults_and_legacy_alias_precedence(self):
        profile = self.directory / 'profile.json'
        profile.write_text('{"temperature": 0, "seed": 17}')
        for flags, expected in (
            ((), (42, [17])),
            (('--seed', '0'), (0, [17])),
            (('--selection-seed', '0'), (0, [17])),
            (('--sampling-seeds', '0'), (42, [0])),
            (('--selection-seed', '3', '--sampling-seeds', '1,2'), (3, [1, 2])),
        ):
            with self.subTest(flags=flags):
                plan = json.loads(
                    self.run_benchmark('--dry-run', *flags, profile=profile, limit=1)
                )
                self.assertEqual((plan['selection_seed'], plan['sampling_seeds']), expected)
        manifest, row = self.fixture_run('--seed', '0', profile=profile, limit=1)
        self.assertEqual(manifest['selection_seed'], 0)
        self.assertEqual(row['sampling_seed'], 17)
        self.assertEqual(json.loads(self.requests[0])['seed'], 17)
        profile.write_text('{}')
        plan = json.loads(self.run_benchmark('--dry-run', '--seed', '5', profile=profile, limit=1))
        self.assertEqual((plan['selection_seed'], plan['sampling_seeds']), (5, [42]))

    def test_legacy_seed_cannot_be_combined_with_split_flags(self):
        for flags in (('--seed', '8', '--selection-seed', '0'), ('--seed', '8', '--sampling-seeds', '0')):
            with self.subTest(flags=flags), self.assertRaises(SystemExit), \
                    contextlib.redirect_stderr(io.StringIO()):
                self.run_benchmark('--dry-run', *flags, limit=1)

    def test_negative_or_oversized_sampling_seeds_are_rejected(self):
        for value in ('--sampling-seeds=-1,2', '--sampling-seeds=4294967295'):
            with self.subTest(value=value), self.assertRaises(SystemExit), \
                    contextlib.redirect_stderr(io.StringIO()):
                self.run_benchmark('--dry-run', value, limit=1)

    def test_manifest_generation_reports_effective_seed(self):
        from bench.manifest import SCHEMA, schema_errors
        manifest = self.fixture_run('--sampling-seeds', '7', limit=1)[0]
        self.assertEqual(manifest['generation']['seed'], 7)
        self.assertEqual(json.loads(self.requests[0])['seed'], 7)
        self.output.unlink()
        self.requests.clear()
        manifest = self.fixture_run('--sampling-seeds', '1,2,3', limit=2)[0]
        self.assertIsNone(manifest['generation']['seed'])
        self.assertEqual([a['seed'] for a in manifest['attempts']], [1, 1, 2, 2, 3, 3])
        self.assertEqual((manifest['selection_seed'], manifest['sampling_seeds']), (42, [1, 2, 3]))
        self.assertEqual([e for e in schema_errors(manifest, SCHEMA)
                          if 'runtime_manifest' not in e and 'numpy' not in e and 'sandbox_python' not in e], [])

    def test_run_help_deprecates_legacy_seed(self):
        stdout = io.StringIO()
        with patch('sys.argv', ['bench', 'run', '--help']), contextlib.redirect_stdout(stdout):
            with self.assertRaises(SystemExit) as help_exit:
                main()
        self.assertEqual(help_exit.exception.code, 0)
        self.assertIn('--seed SEED', stdout.getvalue())
        self.assertIn('deprecated', stdout.getvalue())

    def test_transport_error_result_keeps_sampling_seed(self):
        def unavailable(request, timeout):
            if isinstance(request, str):
                return self.open_endpoint(request, timeout)
            raise urllib.error.URLError('synthetic transport failure')

        with patch('bench.client.OPENER.open', side_effect=unavailable):
            self.run_benchmark('--sampling-seeds', '7,8', limit=1)
        manifest, failed, stop = map(json.loads, self.output.read_text().splitlines())
        self.assertEqual(manifest['sampling_seeds'], [7, 8])
        self.assertEqual(failed['type'], 'result')
        self.assertEqual(failed['sampling_seed'], 7)
        self.assertEqual(failed['request']['seed'], 7)
        self.assertIn('error', failed)
        self.assertEqual(stop['reason'], 'error_requires_inspection')

    def test_published_audit_accepts_legacy_cli_output_and_keeps_strict_checks(self):
        trace = self.directory / 'fixture-model' / 'full-bfcl.jsonl'
        rows = self.fixture_run('--seed', '42', limit=100, output=trace)
        with patch.object(summarize_expanded, 'MODELS', ('fixture-model',)), patch.object(
            summarize_expanded, 'SUITES', {'bfcl': 100},
        ):
            audited = summarize_expanded.audit(self.directory)
            self.assertEqual(audited['models']['fixture-model']['suites']['bfcl']['attempted'], 100)
            for row, key, wrong in (
                (rows[0], 'seed', 41),
                (rows[0], 'repeat', 2),
                (rows[0], 'selection_seed', 41),
                (rows[0], 'sampling_seeds', [42, 43]),
                (rows[1], 'sampling_seed', 41),
                (rows[1]['request'], 'seed', 41),
            ):
                with self.subTest(key=key, wrong=wrong), patch.dict(row, {key: wrong}):
                    trace.write_text(''.join(json.dumps(record) + '\n' for record in rows))
                    with self.assertRaises(AssertionError):
                        summarize_expanded.audit(self.directory)

            del rows[0]['selection_seed'], rows[0]['sampling_seeds']
            for row in rows[1:]:
                del row['sampling_seed']
            trace.write_text(''.join(json.dumps(row) + '\n' for row in rows))
            legacy = summarize_expanded.audit(self.directory)
            self.assertEqual(legacy['models']['fixture-model']['suites']['bfcl']['attempted'], 100)

    def test_overnight_flags_and_score_fields_work_for_all_suites_and_export(self):
        # SHA-256 of newline-joined mock HTTP request bodies before the reporting change.
        expected_request_hashes = {
            'humanevalplus': 'd5a4fcbfe5b7a206aef171e23173f85e791415352df23683adfb3cdd7aab4c09',
            'bfcl': '74224684a2caca1aa5332b477fd3d3fb2f5a955c444e6cf60fa62ee2f558ac67',
            'assist-mini': 'f7e8a85c863c67e61a675689457b4810a191d1e0bc449f4557ec4712e255409e',
        }

        def grade_fixture(task, message):
            score = {'status': 'wrong_answer', 'functional_pass': False, 'strict_pass': False}
            if task['kind'] == 'humanevalplus':
                row = task['source']
                score.update(input_cases=len(row['base_input']) + len(row['plus_input']),
                             reference_cache_key='f' * 64)
            return score

        with (patch('bench.client.OPENER.open', side_effect=self.open_endpoint),
              patch('bench.__main__._preflight', return_value={}),
              patch('bench.__main__.grade', side_effect=grade_fixture)):
            for suite, count in summarize_expanded.SUITES.items():
                output = self.directory / 'fixture-model' / f'full-{suite}.jsonl'
                first_request = len(self.requests)
                self.run_benchmark('--seed', '42', suite=suite, limit=count, output=output)
                requests = self.requests[first_request:]
                self.assertEqual(hashlib.sha256(b'\n'.join(requests)).hexdigest(),
                                 expected_request_hashes[suite])
                report = json.loads(self.invoke('report', str(output)))
                self.assertEqual(report['attempted'], count)
                self.assertEqual(report['wrong_answer'], count)
                self.assertEqual(report['pass_at_1_with_exclusions'], 0.0)
                self.assertEqual(report['pass_at_1_with_exclusions_wilson_95'][0], 0.0)
        summary_path = self.directory / 'summary.json'
        table_path = self.directory / 'REPORT.md'
        args = ['summarize_expanded.py', '--input-root', str(self.directory), '--output']
        with patch.object(summarize_expanded, 'MODELS', ('fixture-model',)):
            with patch('sys.argv', [*args, str(summary_path)]), contextlib.redirect_stdout(io.StringIO()):
                summarize_expanded.main()
            with (patch('sys.argv', [*args, str(table_path), '--format', 'markdown']),
                  contextlib.redirect_stdout(io.StringIO())):
                summarize_expanded.main()
        results = json.loads(summary_path.read_text())['models']['fixture-model']['suites']
        self.assertEqual({suite: row['attempted'] for suite, row in results.items()}, summarize_expanded.SUITES)
        self.assertEqual(len(self.requests), sum(summarize_expanded.SUITES.values()))

        categories = results['bfcl']['categories']
        self.assertEqual(len(categories), 5)
        table = table_path.read_text()
        self.assertIn('Wilson score interval for a proportion over tasks', table)
        self.assertIn('| fixture-model | humanevalplus | All tasks | 0.0000 [0.0000; 0.0229] |', table)
        self.assertIn('| fixture-model | bfcl | All tasks | 0.0000 [0.0000; 0.0370] |', table)
        self.assertIn('| fixture-model | assist-mini | All tasks | 0.0000 [0.0000; 0.1072] |', table)
        cell = '0.0000 [0.0000; 0.1611]'
        for name, counts in categories.items():
            self.assertEqual(counts['attempted'], 20)
            for metric in ('functional', 'strict', 'pass_at_1_with_exclusions', 'pass_at_1_without_exclusions'):
                low, high = counts[f'{metric}_wilson_95']
                self.assertEqual(low, 0.0)
                self.assertAlmostEqual(high, 0.16112515805281935, delta=1e-12)
            cells = ' | '.join([cell] * 4)
            self.assertIn(f'| fixture-model | bfcl | {name} | {cells} |', table)
