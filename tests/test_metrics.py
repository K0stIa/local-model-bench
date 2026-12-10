"""Token and time accounting. Missing server usage stays null."""
import http.server
import json
import pathlib
import subprocess
import sys
import tempfile
import threading
import unittest

from bench.aggregate_comparison import summarize
from bench.metrics import (
    ESTIMATE_LABEL,
    _account_view,
    grading_time,
    build_token_estimate,
    efficiency_table,
    format_metric,
    suite_efficiency,
    task_account,
    turn_account,
    usage_from_response,
)


def response(usage=None, timings=None, **extra):
    payload = {'choices': [{'finish_reason': 'stop', 'message': {'role': 'assistant', 'content': 'ok'}}]}
    if usage is not None:
        payload['usage'] = usage
    if timings is not None:
        payload['timings'] = timings
    payload.update(extra)
    return payload


class UsageTests(unittest.TestCase):
    def test_usage_counts_are_recorded(self):
        counted = usage_from_response(response(usage={
            'prompt_tokens': 10,
            'completion_tokens': 50,
            'total_tokens': 60,
            'completion_tokens_details': {'reasoning_tokens': 20},
        }))
        self.assertEqual(counted['prompt_tokens'], 10)
        self.assertEqual(counted['completion_tokens'], 50)
        self.assertEqual(counted['reasoning_tokens'], 20)
        self.assertEqual(counted['total_tokens'], 60)
        self.assertEqual(counted['source'], 'usage')
        self.assertIs(counted['usage_consistent'], True)

    def test_separately_reported_reasoning_is_included_in_completion(self):
        counted = usage_from_response(response(usage={
            'prompt_tokens': 10,
            'completion_tokens': 30,
            'reasoning_tokens': 20,
            'total_tokens': 60,
        }))
        self.assertEqual(counted['completion_tokens'], 50)
        self.assertEqual(counted['reasoning_tokens'], 20)
        self.assertEqual(counted['total_tokens'], 60)
        self.assertIs(counted['usage_consistent'], True)

    def test_thinking_tokens_are_a_reasoning_count(self):
        counted = usage_from_response(response(usage={
            'prompt_tokens': 4,
            'completion_tokens': 6,
            'total_tokens': 10,
            'completion_tokens_details': {'thinking_tokens': 2},
        }))
        self.assertEqual(counted['reasoning_tokens'], 2)
        self.assertEqual(counted['completion_tokens'], 6)

    def test_reasoning_is_not_added_when_inclusion_is_unproven(self):
        counted = usage_from_response(response(usage={
            'prompt_tokens': 10,
            'completion_tokens': 30,
            'reasoning_tokens': 20,
        }))
        self.assertEqual(counted['completion_tokens'], 30)
        self.assertEqual(counted['reasoning_tokens'], 20)
        self.assertIsNone(counted['total_tokens'])
        self.assertIsNone(counted['usage_consistent'])

    def test_inconsistent_usage_is_kept_and_flagged(self):
        counted = usage_from_response(response(usage={
            'prompt_tokens': 10,
            'completion_tokens': 30,
            'reasoning_tokens': 20,
            'total_tokens': 55,
        }))
        self.assertEqual(counted['completion_tokens'], 30)
        self.assertEqual(counted['total_tokens'], 55)
        self.assertIs(counted['usage_consistent'], False)

    def test_missing_usage_is_null_even_when_timings_have_counts(self):
        counted = usage_from_response(response(timings={
            'prompt_n': 99,
            'prompt_ms': 100,
            'predicted_n': 40,
            'predicted_ms': 250,
        }))
        self.assertIsNone(counted['source'])
        self.assertIsNone(counted['prompt_tokens'])
        self.assertIsNone(counted['completion_tokens'])
        self.assertIsNone(counted['reasoning_tokens'])
        self.assertIsNone(counted['total_tokens'])

    def test_non_integer_and_boolean_counts_are_null(self):
        counted = usage_from_response(response(usage={
            'prompt_tokens': True,
            'completion_tokens': 10.5,
            'total_tokens': 10,
        }))
        self.assertIsNone(counted['prompt_tokens'])
        self.assertIsNone(counted['completion_tokens'])
        self.assertEqual(counted['total_tokens'], 10)


class TurnTests(unittest.TestCase):
    def test_prefill_and_decode_come_from_timings(self):
        turn = turn_account(response(
            usage={'prompt_tokens': 3, 'completion_tokens': 5, 'total_tokens': 8},
            timings={'prompt_ms': 1500, 'predicted_ms': 2500},
        ), 4.25)
        account = task_account([turn])
        self.assertEqual(account['time']['wall_s'], 4.25)
        self.assertEqual(account['time']['prefill_s'], 1.5)
        self.assertEqual(account['time']['decode_s'], 2.5)
        self.assertEqual(account['time']['prefill_decode_source'], 'timings')
        self.assertEqual(account['tokens']['total_tokens'], 8)
        self.assertEqual(account['tokens']['requests'], 1)

    def test_missing_timings_leave_prefill_and_decode_null(self):
        account = task_account([turn_account(response(
            usage={'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2},
        ), 0.5)])
        self.assertEqual(account['time']['wall_s'], 0.5)
        self.assertIsNone(account['time']['prefill_s'])
        self.assertIsNone(account['time']['decode_s'])
        self.assertIsNone(account['time']['prefill_decode_source'])

    def test_negative_timing_is_null_and_does_not_drop_usage(self):
        account = task_account([turn_account(response(
            usage={'prompt_tokens': 2, 'completion_tokens': 2, 'total_tokens': 4},
            timings={'prompt_ms': -5, 'predicted_ms': 1000},
        ), 1)])
        self.assertIsNone(account['time']['prefill_s'])
        self.assertEqual(account['time']['decode_s'], 1)
        self.assertEqual(account['tokens']['total_tokens'], 4)

    def test_multi_turn_sums_every_request(self):
        first = turn_account(response(
            usage={'prompt_tokens': 100, 'completion_tokens': 20, 'total_tokens': 120},
            timings={'prompt_ms': 200, 'predicted_ms': 700},
        ), 1)
        second = turn_account(response(
            usage={'prompt_tokens': 130, 'completion_tokens': 15, 'total_tokens': 145},
            timings={'prompt_ms': 100, 'predicted_ms': 300},
        ), 0.5)
        account = task_account([first, second])
        self.assertEqual(account['tokens']['prompt_tokens'], 230)
        self.assertEqual(account['tokens']['completion_tokens'], 35)
        self.assertEqual(account['tokens']['total_tokens'], 265)
        self.assertEqual(account['tokens']['requests'], 2)
        self.assertEqual(account['time']['wall_s'], 1.5)
        self.assertEqual(account['time']['prefill_s'], 0.3)
        self.assertEqual(account['time']['decode_s'], 1)
        self.assertEqual(len(account['requests_detail']), 2)

    def test_one_turn_without_usage_nulls_the_task_total(self):
        first = turn_account(response(
            usage={'prompt_tokens': 10, 'completion_tokens': 10, 'total_tokens': 20},
        ), 1)
        second = turn_account(response(), 2)
        account = task_account([first, second])
        self.assertIsNone(account['tokens']['total_tokens'])
        self.assertIsNone(account['tokens']['source'])
        self.assertEqual(account['time']['wall_s'], 3)


class AggregateTests(unittest.TestCase):
    def test_totals_medians_and_per_solved(self):
        rows = [
            {'tokens': {'prompt_tokens': 40, 'completion_tokens': 60, 'reasoning_tokens': 10, 'total_tokens': 100},
             'time': {'wall_s': 1, 'prefill_s': 0.2, 'decode_s': 0.7},
             'score': {'functional_pass': True}},
            {'tokens': {'prompt_tokens': 80, 'completion_tokens': 220, 'reasoning_tokens': 20, 'total_tokens': 300},
             'time': {'wall_s': 3, 'prefill_s': 0.4, 'decode_s': 2.5},
             'score': {'functional_pass': True}},
            {'tokens': {'prompt_tokens': 50, 'completion_tokens': 150, 'reasoning_tokens': 0, 'total_tokens': 200},
             'time': {'wall_s': 2, 'prefill_s': 0.3, 'decode_s': 1.5},
             'score': {'functional_pass': False}},
        ]
        efficiency = suite_efficiency(rows)
        self.assertEqual(efficiency['tokens']['total_tokens'], 600)
        self.assertEqual(efficiency['tokens']['prompt_tokens_total'], 170)
        self.assertEqual(efficiency['tokens']['completion_tokens_total'], 430)
        self.assertEqual(efficiency['tokens']['reasoning_tokens_total'], 30)
        self.assertEqual(efficiency['tokens']['median_tokens_per_task'], 200)
        self.assertEqual(efficiency['tokens']['tokens_per_solved_task'], 300.0)
        self.assertEqual(efficiency['tokens']['attempts_missing_usage'], 0)
        self.assertEqual(efficiency['time']['total_wall_s'], 6)
        self.assertEqual(efficiency['time']['median_wall_s'], 2)
        self.assertEqual(efficiency['time']['time_per_solved_task_s'], 3.0)
        self.assertEqual(efficiency['time']['total_prefill_s'], 0.9)
        self.assertEqual(efficiency['time']['total_decode_s'], 4.7)
        self.assertEqual(efficiency['time']['decode_per_solved_task_s'], 2.35)

    def test_missing_usage_does_not_invent_a_total(self):
        rows = [
            {'wall_s': 1.5, 'score': {'functional_pass': True},
             'response': {'timings': {'prompt_n': 40, 'prompt_ms': 500, 'predicted_n': 10, 'predicted_ms': 500}}},
            {'tokens': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2},
             'time': {'wall_s': 2.5, 'prefill_s': None, 'decode_s': None},
             'response': {'usage': {'prompt_tokens': 9, 'completion_tokens': 9, 'total_tokens': 18}},
             'score': {'functional_pass': True}},
        ]
        efficiency = suite_efficiency(rows)
        self.assertEqual(efficiency['tokens']['attempts_with_usage'], 1)
        self.assertEqual(efficiency['tokens']['attempts_missing_usage'], 1)
        self.assertIsNone(efficiency['tokens']['total_tokens'])
        self.assertIsNone(efficiency['tokens']['median_tokens_per_task'])
        self.assertIsNone(efficiency['tokens']['tokens_per_solved_task'])
        self.assertEqual(efficiency['time']['total_wall_s'], 4)
        self.assertIsNone(efficiency['time']['total_prefill_s'])

    def test_recorded_null_is_not_replaced_by_response_usage(self):
        efficiency = suite_efficiency([{
            'tokens': {'prompt_tokens': None, 'completion_tokens': None, 'reasoning_tokens': None, 'total_tokens': None},
            'time': {'wall_s': 1, 'prefill_s': None, 'decode_s': None},
            'response': {'usage': {'prompt_tokens': 5, 'completion_tokens': 5, 'total_tokens': 10}},
            'score': {'functional_pass': True},
        }])
        self.assertIsNone(efficiency['tokens']['total_tokens'])
        self.assertEqual(efficiency['tokens']['attempts_missing_usage'], 1)

    def test_legacy_row_reads_usage_and_timings(self):
        efficiency = suite_efficiency([{
            'task': 'code_old',
            'wall_s': 1.5,
            'response': {
                'usage': {'prompt_tokens': 4, 'completion_tokens': 6, 'total_tokens': 10},
                'timings': {'prompt_ms': 100, 'predicted_ms': 400},
            },
            'score': {'functional_pass': True},
        }])
        self.assertEqual(efficiency['tokens']['total_tokens'], 10)
        self.assertEqual(efficiency['tokens']['median_tokens_per_task'], 10)
        self.assertEqual(efficiency['tokens']['tokens_per_solved_task'], 10.0)
        self.assertEqual(efficiency['time']['total_wall_s'], 1.5)
        self.assertEqual(efficiency['time']['total_prefill_s'], 0.1)
        self.assertEqual(efficiency['time']['total_decode_s'], 0.4)

    def test_no_solved_task_leaves_the_ratio_null(self):
        efficiency = suite_efficiency([{
            'tokens': {'prompt_tokens': 2, 'completion_tokens': 2, 'total_tokens': 4},
            'time': {'wall_s': 1, 'prefill_s': None, 'decode_s': None},
            'score': {'functional_pass': False},
        }])
        self.assertEqual(efficiency['tokens']['total_tokens'], 4)
        self.assertIsNone(efficiency['tokens']['tokens_per_solved_task'])
        self.assertIsNone(efficiency['time']['time_per_solved_task_s'])

    def test_multi_turn_total_is_not_replaced_by_the_last_response(self):
        efficiency = suite_efficiency([{
            'tokens': {'prompt_tokens': 230, 'completion_tokens': 35, 'total_tokens': 265},
            'time': {'wall_s': 1.5, 'prefill_s': 0.3, 'decode_s': 1},
            'response': {'usage': {'prompt_tokens': 130, 'completion_tokens': 15, 'total_tokens': 145}},
            'score': {'functional_pass': True},
        }])
        self.assertEqual(efficiency['tokens']['total_tokens'], 265)

    def test_comparison_summary_adds_efficiency_without_raw_text(self):
        row = {
            'task': 'code_test',
            'wall_s': 2,
            'request': {'secret': 'PRIVATE'},
            'response': {
                'content': 'PRIVATE',
                'usage': {'prompt_tokens': 3, 'completion_tokens': 5, 'total_tokens': 8},
                'timings': {'prompt_ms': 1000, 'predicted_ms': 2000},
            },
            'score': {'functional_pass': True, 'strict_pass': True},
        }
        summary = summarize([row])
        self.assertNotIn('PRIVATE', json.dumps(summary))
        self.assertEqual(summary['coding']['tokens']['total_tokens'], 8)
        self.assertEqual(summary['coding']['time']['total_wall_s'], 2)
        self.assertEqual(summary['coding']['time']['total_prefill_s'], 1)
        self.assertEqual(summary['coding']['time']['total_decode_s'], 2)
        self.assertEqual(summary['coding']['prompt_tokens']['median'], 3)
        self.assertIsNone(summary['agents']['tokens']['total_tokens'])

    def test_attempt_task_time(self):
        for wall, elapsed, grading, total in (
            (1.2345, 0.12346, 0.1235, 1.358),
            (None, 0.125, 0.125, None),
            (1.25, None, None, None),
        ):
            with self.subTest(wall=wall, elapsed=elapsed):
                timing = {'wall_s': wall, **grading_time(wall, elapsed)}
                for measurement in (timing, _account_view({'time': timing})):
                    self.assertEqual(measurement['wall_s'], wall)
                    self.assertEqual(measurement['grading_s'], grading)
                    self.assertEqual(measurement['total_task_s'], total)
        for row in ({'wall_s': 1}, {'time': {'wall_s': 1}}):
            view = _account_view(row)
            self.assertIsNone(view['grading_s'])
            self.assertIsNone(view['total_task_s'])

    def test_account_view_recomputes_incorrect_recorded_task_time(self):
        row = {'time': {'wall_s': 1.2345, 'grading_s': 0.1235, 'total_task_s': 99}}
        self.assertEqual(_account_view(row)['total_task_s'], 1.358)

    def test_table_renders_missing_as_na(self):
        present = suite_efficiency([{
            'tokens': {'prompt_tokens': 100, 'completion_tokens': 300, 'total_tokens': 400},
            'time': {'wall_s': 4, 'prefill_s': 0.6, 'decode_s': 3.2,
                     'grading_s': 1.25, 'total_task_s': 5.25},
            'score': {'functional_pass': True},
        }])
        missing = suite_efficiency([{'wall_s': 1, 'score': {'functional_pass': False}}])
        table = efficiency_table([('example', 'custom', present), ('old-run', 'custom', missing)])
        self.assertEqual(table.splitlines(), [
            '| Model | Suite | Total tokens | Median tokens/task | Tokens/solved | '
            'Total time s | Median time s | Time/solved s | Prefill s | Decode s | Total task s | Median task s |',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
            '| example | custom | 400 | 400 | 400 | 4 | 4 | 4 | 0.6 | 3.2 | 5.25 | 5.25 |',
            '| old-run | custom | n/a | n/a | n/a | 1 | 1 | n/a | n/a | n/a | n/a | n/a |',
        ])
        self.assertEqual(present['time']['attempts_with_total_task'], 1)
        for key in ('attempts_with_total_task', 'total_task_s_total', 'median_total_task_s'):
            self.assertNotIn(key, missing['time'])
        self.assertEqual(efficiency_table([('old-run', 'custom', missing)]).splitlines(), [
            '| Model | Suite | Total tokens | Median tokens/task | Tokens/solved | '
            'Total time s | Median time s | Time/solved s | Prefill s | Decode s |',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|',
            '| old-run | custom | n/a | n/a | n/a | 1 | 1 | n/a | n/a | n/a |',
        ])
        mixed = suite_efficiency([{'time': {'wall_s': 4, 'grading_s': 1.25, 'total_task_s': 5.25}},
                                  {'wall_s': 1}])['time']
        self.assertEqual(mixed['attempts_with_total_task'], 1)
        self.assertIsNone(mixed['total_task_s_total'])
        self.assertIsNone(mixed['median_total_task_s'])
        self.assertEqual(format_metric(None), 'n/a')


class EstimateTests(unittest.TestCase):
    def test_estimate_is_labeled_and_counts_reasoning_separately(self):
        seen = []

        def tokenize(text):
            seen.append(text)
            return len(text.split())

        estimate = build_token_estimate(
            tokenize,
            [{'role': 'user', 'content': 'hello world'}],
            {'role': 'assistant', 'content': 'final answer', 'reasoning_content': 'hidden thought'},
        )
        self.assertEqual(estimate['source'], 'tokenize')
        self.assertEqual(estimate['label'], ESTIMATE_LABEL)
        self.assertIn('not server usage', estimate['label'])
        self.assertEqual(estimate['prompt_tokens'], 2)
        self.assertEqual(estimate['completion_tokens'], 2)
        self.assertEqual(estimate['reasoning_tokens'], 2)
        self.assertEqual(estimate['total_tokens'], 6)
        self.assertEqual(seen[0], 'hello world')
        self.assertNotIn('hidden thought', seen[1])

    def test_tool_calls_are_part_of_the_completion_estimate(self):
        def tokenize(text):
            if text != 'read':
                self.assertIn('GetLiveContext', text)
            return 7

        estimate = build_token_estimate(
            tokenize,
            [{'role': 'user', 'content': 'read'}],
            {'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'call_1', 'function': {'name': 'GetLiveContext'}}]},
        )
        self.assertEqual(estimate['completion_tokens'], 7)
        self.assertIsNone(estimate['reasoning_tokens'])


class ServerTests(unittest.TestCase):
    def test_tokenize_uses_the_server_root(self):
        seen = {}

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                return

            def do_POST(self):
                length = int(self.headers['Content-Length'])
                seen['path'] = self.path
                seen['body'] = json.loads(self.rfile.read(length))
                data = json.dumps({'tokens': [1, 2, 3]}).encode()
                self.send_response(200)
                self.end_headers()
                self.wfile.write(data)

        server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            from bench.client import count_tokens
            count = count_tokens(f'http://127.0.0.1:{server.server_port}/v1', 'hello', 5)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()
        self.assertEqual(count, 3)
        self.assertEqual(seen['path'], '/tokenize')
        self.assertEqual(seen['body'], {'content': 'hello', 'add_special': False})


class HarnessTests(unittest.TestCase):
    def _serve(self, handler):
        server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server

    def _run(self, server, output, extra=()):
        command = [
            sys.executable, '-m', 'bench', 'run',
            '--endpoint', f'http://127.0.0.1:{server.server_port}/v1',
            '--model', 'fixture-model',
            '--suite', 'custom',
            '--task', 'agent_units',
            '--profile', 'profiles/native-default.json',
            '--output', str(output),
            *extra,
        ]
        return subprocess.run(command, capture_output=True, text=True, timeout=15)

    def test_run_records_usage_and_server_time(self):
        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                return

            def do_GET(self):
                body = [{'is_processing': False}] if self.path == '/slots' else {}
                status = 200 if self.path == '/slots' else 404
                data = json.dumps(body).encode()
                self.send_response(status)
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                length = int(self.headers['Content-Length'])
                self.rfile.read(length)
                payload = {
                    'choices': [{
                        'finish_reason': 'stop',
                        'message': {
                            'role': 'assistant',
                            'content': '{"energy_wh":300,"average_w":450,"autonomy_hours":4}',
                        },
                    }],
                    'usage': {
                        'prompt_tokens': 12,
                        'completion_tokens': 18,
                        'total_tokens': 40,
                        'reasoning_tokens': 10,
                    },
                    'timings': {'prompt_ms': 200, 'predicted_ms': 800, 'prompt_n': 99, 'predicted_n': 99},
                }
                data = json.dumps(payload).encode()
                self.send_response(200)
                self.end_headers()
                self.wfile.write(data)

        server = self._serve(Handler)
        with tempfile.TemporaryDirectory() as directory:
            output = pathlib.Path(directory) / 'result.jsonl'
            result = self._run(server, output)
            self.assertEqual(result.returncode, 0, result.stderr)
            rows = [json.loads(line) for line in output.read_text().splitlines()]
            attempt = rows[1]
            self.assertTrue(attempt['score']['functional_pass'])
            self.assertEqual(attempt['tokens']['prompt_tokens'], 12)
            self.assertEqual(attempt['tokens']['completion_tokens'], 28)
            self.assertEqual(attempt['tokens']['reasoning_tokens'], 10)
            self.assertEqual(attempt['tokens']['total_tokens'], 40)
            self.assertEqual(attempt['tokens']['source'], 'usage')
            self.assertEqual(attempt['time']['prefill_s'], 0.2)
            self.assertEqual(attempt['time']['decode_s'], 0.8)
            self.assertEqual(attempt['wall_s'], attempt['time']['wall_s'])
            self.assertEqual(attempt['wall_s'], attempt['request_accounts'][0]['wall_s'])
            self.assertGreaterEqual(attempt['time']['grading_s'], 0)
            self.assertEqual(attempt['time']['total_task_s'],
                             round(attempt['wall_s'] + attempt['time']['grading_s'], 4))
            self.assertNotIn('token_estimate', attempt)
            self.assertEqual(len(attempt['request_accounts']), 1)

    def test_run_without_usage_records_null_and_optional_estimate(self):
        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                return

            def do_GET(self):
                body = [{'is_processing': False}] if self.path == '/slots' else {}
                status = 200 if self.path == '/slots' else 404
                data = json.dumps(body).encode()
                self.send_response(status)
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                length = int(self.headers['Content-Length'])
                self.rfile.read(length)
                if self.path == '/tokenize':
                    payload = {'tokens': [1, 2, 3, 4]}
                else:
                    payload = {
                        'choices': [{
                            'finish_reason': 'stop',
                            'message': {
                                'role': 'assistant',
                                'content': '{"energy_wh":300,"average_w":450,"autonomy_hours":4}',
                            },
                        }],
                        'timings': {'prompt_n': 50, 'predicted_n': 8, 'prompt_ms': 10, 'predicted_ms': 20},
                    }
                data = json.dumps(payload).encode()
                self.send_response(200)
                self.end_headers()
                self.wfile.write(data)

        server = self._serve(Handler)
        with tempfile.TemporaryDirectory() as directory:
            output = pathlib.Path(directory) / 'result.jsonl'
            result = self._run(server, output, extra=('--estimate-tokens',))
            self.assertEqual(result.returncode, 0, result.stderr)
            attempt = [json.loads(line) for line in output.read_text().splitlines()][1]
            self.assertIsNone(attempt['tokens']['prompt_tokens'])
            self.assertIsNone(attempt['tokens']['completion_tokens'])
            self.assertIsNone(attempt['tokens']['total_tokens'])
            self.assertIsNone(attempt['tokens']['source'])
            self.assertEqual(attempt['time']['prefill_s'], 0.01)
            self.assertEqual(attempt['token_estimate']['source'], 'tokenize')
            self.assertIn('not server usage', attempt['token_estimate']['label'])
            self.assertEqual(attempt['token_estimate']['prompt_tokens'], 4)
            self.assertEqual(attempt['token_estimate']['completion_tokens'], 4)
            self.assertNotEqual(attempt['tokens']['total_tokens'], attempt['token_estimate']['total_tokens'])

    def test_transport_error_records_null_tokens_and_stops(self):
        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                return

            def do_GET(self):
                data = json.dumps([{'is_processing': False}]).encode()
                self.send_response(200)
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                length = int(self.headers['Content-Length'])
                self.rfile.read(length)
                self.send_response(500)
                self.end_headers()
                self.wfile.write(b'no')

        server = self._serve(Handler)
        with tempfile.TemporaryDirectory() as directory:
            output = pathlib.Path(directory) / 'result.jsonl'
            result = self._run(server, output)
            self.assertEqual(result.returncode, 0, result.stderr)
            rows = [json.loads(line) for line in output.read_text().splitlines()]
            attempt = rows[1]
            self.assertIn('error', attempt)
            self.assertIsNone(attempt['tokens']['total_tokens'])
            self.assertIsNone(attempt['tokens']['source'])
            self.assertIsInstance(attempt['wall_s'], float)
            self.assertEqual(attempt['time']['wall_s'], attempt['wall_s'])
            self.assertIsNone(attempt['time']['prefill_s'])
            self.assertIsNone(attempt['time']['grading_s'])
            self.assertIsNone(attempt['time']['total_task_s'])
            self.assertEqual(rows[2], {'type': 'stop', 'reason': 'error_requires_inspection'})

    def test_report_renders_legacy_rows_without_inventing_tokens(self):
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / 'legacy.jsonl'
            rows = [
                {'type': 'manifest', 'model': 'old'},
                {'type': 'result', 'task': 'a', 'wall_s': 1.25, 'score': {'functional_pass': True, 'strict_pass': False}},
                {'type': 'result', 'task': 'b', 'wall_s': 2.75, 'response': {'usage': {'prompt_tokens': 4, 'completion_tokens': 6, 'total_tokens': 10}},
                 'score': {'functional_pass': False, 'strict_pass': False}},
            ]
            path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
            result = subprocess.run([sys.executable, '-m', 'bench', 'report', str(path)], capture_output=True, text=True, timeout=15)
            self.assertEqual(result.returncode, 0, result.stderr)
            payload = json.loads(result.stdout)
            self.assertEqual(payload['attempted'], 2)
            self.assertEqual(payload['functional'], 1)
            self.assertEqual(payload['wall_seconds'], 4)
            self.assertIsNone(payload['tokens']['total_tokens'])
            self.assertIsNone(payload['tokens']['tokens_per_solved_task'])
            self.assertEqual(payload['time']['total_wall_s'], 4)
            self.assertEqual(payload['time']['median_wall_s'], 2)
            self.assertIsNone(payload['time']['total_prefill_s'])


class ExpandedSummaryTests(unittest.TestCase):
    def test_auditor_attaches_efficiency(self):
        import importlib.util
        import inspect
        path = pathlib.Path(__file__).resolve().parents[1] / 'scripts' / 'summarize_expanded.py'
        spec = importlib.util.spec_from_file_location('expanded_summary_metrics', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        rows = [{
            'tokens': {'prompt_tokens': 2, 'completion_tokens': 3, 'total_tokens': 5},
            'time': {'wall_s': 1.25, 'prefill_s': 0.25, 'decode_s': 0.75},
            'score': {'functional_pass': True},
        }]
        annotated = module.apply_efficiency({'attempted': 1}, rows)
        self.assertEqual(annotated['attempted'], 1)
        self.assertEqual(annotated['tokens']['total_tokens'], 5)
        self.assertEqual(annotated['tokens']['tokens_per_solved_task'], 5.0)
        self.assertEqual(annotated['time']['total_wall_s'], 1.25)
        self.assertEqual(annotated['time']['time_per_solved_task_s'], 1.25)
        self.assertIn('apply_efficiency', inspect.getsource(module.audit))
        self.assertIn('suite_efficiency(all_rows)', inspect.getsource(module.audit))
