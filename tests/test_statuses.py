"""Attempt statuses across execution, grading, JSONL, and reports."""
import contextlib
import io
import json
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from bench import assist_mini, bfcl
from bench.__main__ import main
from bench.aggregate_comparison import summarize
from bench.humanevalplus import grade
from bench.sandbox import execute
from bench.status import execution_status, result_status


def traceback_for(exception):
    return ('Traceback (most recent call last):\n'
            '  File "candidate", line 1, in <module>\n'
            f'{exception}\n')


def fake_launcher(*, returncode=1, stderr='', stdout='', started=True,
                  completed=False, wall_timeout=False):
    """Write the launcher logs and simulate a wait result."""
    def launch(command, **kwargs):
        out, err = kwargs['stdout'], kwargs['stderr']
        bootstrap = Path(command[command.index('/work/candidate.py') - 1]).read_text()
        start = re.search(r'BENCH_STARTED_[a-f0-9]+', bootstrap).group()
        done = re.search(r'BENCH_COMPLETE_[a-f0-9]+', bootstrap).group()
        output = (start + '\n' if started else '') + stdout
        if completed:
            output += done + '\n'
        out.write(output.encode())
        err.write(stderr.encode())
        out.flush()
        err.flush()

        def wait(timeout=None):
            if timeout is not None and wall_timeout:
                raise subprocess.TimeoutExpired(command, timeout)
            return returncode

        return SimpleNamespace(pid=1234, returncode=returncode, wait=wait)
    return launch


class ExecutionStatusTests(unittest.TestCase):
    def run_fake(self, **outcome):
        with (patch('bench.sandbox.shutil.which', return_value='bwrap'),
              patch('bench.sandbox.subprocess.Popen', side_effect=fake_launcher(**outcome)),
              patch('bench.sandbox.os.killpg')):
            return execute('assert True')

    def assert_status(self, expected, **outcome):
        result = self.run_fake(**outcome)
        self.assertEqual(result['status'], expected)
        self.assertEqual(result['passed'], expected == 'pass')
        return result

    def test_pass_requires_completion_and_ignores_stderr(self):
        self.assert_status('pass', returncode=0, completed=True)
        self.assert_status('pass', returncode=0, completed=True, stderr='bwrap: user output')
        self.assert_status('runtime_error', returncode=0)

    def test_wrong_answer_assertions(self):
        for error in ('AssertionError', 'AssertionError: incorrect',
                      'AssertionError: details\nMemoryError'):
            with self.subTest(error=error):
                self.assert_status('wrong_answer', stderr=traceback_for(error))

    def test_runtime_error_for_candidate_exceptions_and_early_exits(self):
        self.assert_status('runtime_error', stderr=traceback_for('ValueError: wrong'))
        self.assert_status('runtime_error', stderr='MemoryError\n', returncode=2)
        self.assert_status('runtime_error', returncode=-signal.SIGTERM)

    def test_format_error_for_invalid_python(self):
        for error in ('SyntaxError: invalid syntax', 'IndentationError: unexpected indent',
                      'TabError: inconsistent use of tabs and spaces'):
            with self.subTest(error=error):
                self.assert_status('format_error', stderr=traceback_for(error))

    def test_out_of_memory_for_memory_exceptions(self):
        for error in ('MemoryError', 'MemoryError: allocation failed',
                      'numpy.core._exceptions._ArrayMemoryError: unable to allocate'):
            with self.subTest(error=error):
                self.assert_status('oom', stderr=traceback_for(error))
        self.assert_status('oom', returncode=137, stderr=traceback_for('MemoryError'))

    def test_cpu_timeout_requires_signal_evidence(self):
        self.assert_status('timeout_cpu', returncode=-signal.SIGXCPU)
        self.assert_status('timeout_cpu', returncode=128 + signal.SIGXCPU)
        self.assert_status('runtime_error', stderr='SIGXCPU\n')

    def test_wall_timeout_takes_precedence_over_candidate_exit(self):
        for returncode in (-signal.SIGKILL, 137, -signal.SIGXCPU):
            with self.subTest(returncode=returncode):
                result = self.assert_status('timeout_wall', returncode=returncode,
                                            wall_timeout=True, stderr=traceback_for('MemoryError'))
                self.assertTrue(result['timeout'])

    def test_unexplained_kill_preserves_evidence_without_guessing_cause(self):
        for returncode, stderr in ((137, ''), (-signal.SIGKILL, ''), (137, 'MemoryError\n')):
            with self.subTest(returncode=returncode, stderr=stderr):
                result = self.assert_status('unknown', returncode=returncode, stderr=stderr)
                self.assertEqual(result['returncode'], returncode)
                self.assertEqual(result['status_reason'], 'ambiguous_sigkill')

    def test_missing_bootstrap_is_infra_even_for_timeout_or_memory_error(self):
        for outcome in ({}, {'wall_timeout': True}, {'stderr': traceback_for('MemoryError')}):
            with self.subTest(outcome=outcome):
                result = self.assert_status('infra_error', started=False, **outcome)
                self.assertEqual(result['status_reason'], 'sandbox_not_started')


class CpuEvidenceAndTracebackTests(unittest.TestCase):
    def test_sigkill_after_cpu_budget_wall_time_is_timeout_cpu(self):
        for returncode in (137, -signal.SIGKILL):
            with self.subTest(returncode=returncode):
                self.assertEqual(execution_status(passed=False, returncode=returncode, timeout=False,
                                                  stderr='', wall_s=60.03, cpu_limit_s=60), 'timeout_cpu')

    def test_fast_sigkill_stays_unknown(self):
        self.assertEqual(execution_status(passed=False, returncode=137, timeout=False,
                                          stderr='', wall_s=12.0, cpu_limit_s=60), 'unknown')

    def test_exception_line_without_traceback_header(self):
        stderr = '  File "candidate", line 17, in compare\nAssertionError\n'
        self.assertEqual(execution_status(passed=False, returncode=1, timeout=False, stderr=stderr),
                         'wrong_answer')

    def test_indented_exception_message_lines_are_not_frames(self):
        frame = 'Traceback (most recent call last):\n  File "candidate", line 3, in <module>\n    assert False, msg\n'
        for stderr, expected in (
                (frame + 'AssertionError: mismatch\n  expected: 1\n  actual: 2\n', 'wrong_answer'),
                (frame + 'MemoryError: allocation failed\n  details\n', 'oom'),
                ('  File "candidate", line 1\n    def f(:\n          ^\nSyntaxError: invalid syntax\n', 'format_error')):
            with self.subTest(stderr=stderr):
                self.assertEqual(execution_status(passed=False, returncode=1, timeout=False, stderr=stderr),
                                 expected)

    def test_live_assert_with_indented_message_is_wrong_answer(self):
        result = execute('assert False, "mismatch\\n  expected: 1\\n  actual: 2"')
        self.assertEqual(result['status'], 'wrong_answer')

    def test_legacy_row_uses_recorded_wall_and_limit_evidence(self):
        row = {'score': {'functional_pass': False,
                         'execution': {'returncode': 137, 'timeout': False, 'stderr': '',
                                       'wall_s': 60.0352, 'cpu_limit_s': 60}}}
        self.assertEqual(result_status(row), 'timeout_cpu')

    def test_legacy_humanevalplus_163_kills_from_public_20261107(self):
        # returncode/wall_s as recorded in results/public-20261107/SUMMARY.json
        # (gemma26, laguna, qwen27, gemma12); legacy rows have no cpu_limit_s.
        for wall_s in (60.0877, 60.0361, 60.0352, 60.0324):
            row = {'task': 'HumanEval/163',
                   'score': {'functional_pass': False, 'strict_pass': False, 'input_cases': 1000,
                             'execution': {'returncode': 137, 'timeout': False, 'stderr': '',
                                           'wall_s': wall_s}}}
            with self.subTest(wall_s=wall_s):
                self.assertEqual(result_status(row), 'timeout_cpu')

    def test_legacy_kill_without_limit_evidence_stays_unknown(self):
        row = {'score': {'functional_pass': False,
                         'execution': {'returncode': 137, 'timeout': False, 'stderr': '', 'wall_s': 60.1}}}
        self.assertEqual(result_status(row), 'unknown')


class HumanEvalPlusStatusTests(unittest.TestCase):
    # The residual oracle has no reference cache, so the fake launcher tests
    # candidate setup and diagnostic truncation independently of generation.
    task = {'source': {'entry_point': 'find_zero', 'atol': 0,
                       'base_input': [[[0, 1]]], 'plus_input': []}}

    def grade_fake(self, **outcome):
        with (patch('bench.sandbox.shutil.which', return_value='bwrap'),
              patch('bench.sandbox.subprocess.Popen', side_effect=fake_launcher(**outcome)),
              patch('bench.sandbox.os.killpg')):
            return grade(self.task, {'content': 'def find_zero(xs): return 0'})

    def test_candidate_setup_failure_is_infra_error_before_marker(self):
        for outcome in ({'stderr': traceback_for('AssertionError')},
                        {'returncode': 137}, {'wall_timeout': True, 'stdout': 'not REFERENCE_READY\n'}):
            with self.subTest(outcome=outcome):
                score = self.grade_fake(**outcome)
                self.assertEqual(score['status'], 'infra_error')
                self.assertEqual(score['execution']['status_reason'], 'reference_not_ready')
                self.assertFalse(score['functional_pass'])
                self.assertEqual(score['input_cases'], 1)

    def test_candidate_failure_after_reference_is_scored_even_if_stdout_is_capped(self):
        stdout = 'x' * 16000 + '\nREFERENCE_READY\n'
        score = self.grade_fake(stdout=stdout, stderr=traceback_for('AssertionError'))
        self.assertEqual(score['status'], 'wrong_answer')
        self.assertFalse(score['functional_pass'])
        self.assertEqual(len(score['execution']['stdout']), 16000)


class LiveSandboxStatusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not shutil.which('bwrap'):
            raise unittest.SkipTest('bubblewrap is unavailable')
        probe = execute('pass')
        stderr = probe['stderr']
        if probe.get('status_reason') == 'sandbox_not_started' and 'Operation not permitted' in stderr and (
                'NETLINK_ROUTE' in stderr or 'namespace' in stderr):
            raise unittest.SkipTest(stderr.strip())

    def test_pass(self):
        self.assertEqual(execute('assert True')['status'], 'pass')

    def test_wrong_answer(self):
        self.assertEqual(execute('assert False')['status'], 'wrong_answer')

    def test_runtime_error(self):
        self.assertEqual(execute('raise ValueError("fixture")')['status'], 'runtime_error')

    def test_format_error(self):
        self.assertEqual(execute('def f(:')['status'], 'format_error')

    def test_oom_when_allocating_two_gib(self):
        self.assertEqual(execute('bytearray(2 * 1024**3)')['status'], 'oom')

    def test_oom_when_raising_memory_error(self):
        self.assertEqual(execute('raise MemoryError')['status'], 'oom')

    def test_infinite_loop_hard_cpu_limit_kill_is_timeout_cpu(self):
        result = execute('while True: pass', timeout=6, cpu_seconds=1)
        self.assertFalse(result['timeout'])
        self.assertIn(result['returncode'], (137, -signal.SIGKILL))
        self.assertGreaterEqual(result['wall_s'], 1)
        self.assertEqual(result['status'], 'timeout_cpu')
        self.assertEqual(result['status_reason'], 'cpu_limit_reached')

    def test_immediate_sigkill_is_unknown(self):
        result = execute('import os, signal\nos.kill(os.getpid(), signal.SIGKILL)', timeout=6, cpu_seconds=5)
        self.assertIn(result['returncode'], (137, -signal.SIGKILL))
        self.assertEqual(result['status'], 'unknown')
        self.assertEqual(result['status_reason'], 'ambiguous_sigkill')

    def test_wrong_answer_when_stderr_head_is_truncated(self):
        source = 'import sys\nsys.stderr.write("x" * 20000 + "\\n")\nassert False'
        result = execute(source)
        self.assertNotIn('Traceback', result['stderr'][:20])
        self.assertEqual(result['status'], 'wrong_answer')

    def test_infinite_loop_soft_cpu_limit_produces_timeout_cpu(self):
        code = ('import resource\n'
                'resource.setrlimit(resource.RLIMIT_CPU, (1, 4))\n'
                'while True: pass')
        self.assertEqual(execute(code, timeout=6, cpu_seconds=4)['status'], 'timeout_cpu')

    def test_timeout_wall(self):
        self.assertEqual(execute('import time\ntime.sleep(10)', timeout=1)['status'], 'timeout_wall')


class ProtocolStatusTests(unittest.TestCase):
    def test_bfcl_preserves_pass_semantics_and_reports_format_wrong_and_infra(self):
        task = {'source': {'ground_truth': [{'f': {'x': [1]}}], 'question': {'function': [
            {'name': 'f', 'parameters': {'properties': {'x': {'type': 'integer'}}, 'required': ['x']}},
        ]}}, 'name_mapping': {'f': 'f'}}
        for args, name, expected in (('{"x":1}', 'f', 'pass'), ('{"x":2}', 'f', 'wrong_answer'),
                                     ('{"x":1}', 'unknown', 'wrong_answer'),
                                     ('{"x":', 'f', 'format_error'), ('[]', 'f', 'format_error'),
                                     ('{"x":1,"x":2}', 'f', 'format_error')):
            with self.subTest(args=args, name=name):
                msg = {'tool_calls': [{'type': 'function', 'function': {'name': name, 'arguments': args}}]}
                score = bfcl.grade(task, msg)
                self.assertEqual(score['status'], expected)
                self.assertEqual(score['functional_pass'], expected == 'pass')
                self.assertFalse(score['strict_pass'])
        self.assertEqual(bfcl.grade({}, {})['status'], 'infra_error')

    def test_bfcl_checker_exception_fails_attempt_without_stopping_run(self):
        task = {'source': {'ground_truth': [{'f': {'x': [1]}}], 'question': {'function': [
            {'name': 'f', 'parameters': {'properties': {'x': {'type': 'integer'}}, 'required': ['x']}},
        ]}}, 'name_mapping': {'f': 'f'}}
        msg = {'tool_calls': [{'type': 'function', 'function': {'name': 'f', 'arguments': '{"x":1}'}}]}
        with patch('bench.bfcl.ast_checker', side_effect=TypeError('boom')):
            score = bfcl.grade(task, msg)
        self.assertEqual(score['status'], 'unknown')
        self.assertEqual(score['official_ast_error']['type'], 'checker_exception')
        self.assertFalse(score['functional_pass'])

    def test_assist_mini_preserves_pass_semantics_and_reports_format_wrong_and_infra(self):
        task = {'response_mode': 'json', 'expected': {'x': 1}}
        for answer, expected in (('{"x":1}', 'pass'), ('{"x":2}', 'wrong_answer'),
                                 ('{"x":', 'format_error'), ('[]', 'format_error'),
                                 ('{"x":1,"x":2}', 'format_error')):
            with self.subTest(answer=answer):
                score = assist_mini.grade(task, {'content': answer})
                self.assertEqual(score['status'], expected)
                self.assertEqual(score['functional_pass'], expected == 'pass')
        self.assertEqual(assist_mini.grade({'response_mode': 'invalid'}, {})['status'], 'infra_error')
        self.assertEqual(assist_mini.grade({'response_mode': 'json'}, {'content': '{}'})['status'],
                         'infra_error')


STATUS_NAMES = ('pass', 'wrong_answer', 'runtime_error', 'timeout_cpu', 'timeout_wall',
                'oom', 'infra_error', 'truncated', 'format_error', 'unknown')


class ResultReportTests(unittest.TestCase):
    def run_cli(self, *args):
        output = io.StringIO()
        with patch.object(sys, 'argv', ['bench', *args]), contextlib.redirect_stdout(output):
            main()
        return output.getvalue()

    def test_jsonl_marks_truncation_and_preserves_infrastructure_stop(self):
        cases = (
            ({'choices': [{'finish_reason': 'length', 'message': {'content': '{}'}}]}, 'truncated'),
            ({'choices': [{'finish_reason': 'stop', 'message': {'content': '{'}}]}, 'format_error'),
            (TimeoutError('fixture transport timeout'), 'infra_error'),
            ({'choices': [
                {'finish_reason': 'stop', 'message': {'content': '{"energy_wh":1250}'}}]}, 'pass'),
        )
        for response, expected in cases:
            with self.subTest(expected=expected), tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / 'run.jsonl'
                with (patch('bench.__main__.ensure_idle', return_value=None),
                      patch('bench.__main__.complete',
                            side_effect=[response])):
                    self.run_cli('run', '--endpoint', 'http://127.0.0.1/v1', '--model', 'fixture',
                                 '--suite', 'assist-mini', '--task', 'assist-mini/unit_conversion/0',
                                 '--profile', 'profiles/native-default.json', '--output', str(output))
                _, result, *later = map(json.loads, output.read_text().splitlines())
                self.assertEqual(result['score']['status'], expected)
                self.assertEqual(result['score']['functional_pass'], expected == 'pass')
                self.assertEqual(bool(later), expected == 'infra_error')
                if expected == 'truncated':
                    self.assertTrue(result['score']['truncated'])

    def test_bfcl_length_finish_overrides_format_error_in_jsonl(self):
        response = {'choices': [{'finish_reason': 'length', 'message': {'tool_calls': 'partial'}}]}
        with (tempfile.TemporaryDirectory() as directory,
              patch('bench.__main__.ensure_idle', return_value=None),
              patch('bench.__main__.complete', return_value=response)):
            output = Path(directory) / 'run.jsonl'
            self.run_cli('run', '--endpoint', 'http://127.0.0.1/v1', '--model', 'fixture',
                         '--suite', 'bfcl', '--limit', '1', '--profile', 'profiles/native-default.json',
                         '--output', str(output))
            _, result = map(json.loads, output.read_text().splitlines())
        self.assertEqual(result['score']['status'], 'truncated')
        self.assertFalse(result['score']['functional_pass'])
        self.assertFalse(result['score']['strict_pass'])

    def test_grader_infra_keeps_diagnostics_and_stops_even_after_length_finish(self):
        response = {'choices': [{'finish_reason': 'length', 'message': {'content': '{}'}}]}
        score = {'status': 'infra_error', 'functional_pass': False, 'strict_pass': False,
                 'execution': {'status_reason': 'reference_not_ready', 'stderr': 'fixture details'}}
        with (tempfile.TemporaryDirectory() as directory,
              patch('bench.__main__.ensure_idle', return_value=None),
              patch('bench.__main__.complete', return_value=response),
              patch('bench.__main__.grade', return_value=score)):
            output = Path(directory) / 'run.jsonl'
            self.run_cli('run', '--endpoint', 'http://127.0.0.1/v1', '--model', 'fixture',
                         '--suite', 'assist-mini', '--limit', '2', '--profile', 'profiles/native-default.json',
                         '--output', str(output))
            _, result, stop = map(json.loads, output.read_text().splitlines())
        self.assertEqual(result['score']['status'], 'infra_error')
        self.assertIn('reference_not_ready', result['error'])
        self.assertEqual(stop['reason'], 'error_requires_inspection')

    def test_status_counts_sum_to_attempted_in_cli_and_comparison(self):
        rows = [{'type': 'result', 'task': f'code_{i}', 'wall_s': 1,
                 'score': {'status': name, 'functional_pass': name == 'pass'}}
                for i, name in enumerate(STATUS_NAMES)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'results.jsonl'
            path.write_text('\n'.join(map(json.dumps, rows)) + '\n')
            report = json.loads(self.run_cli('report', str(path)))
        for metrics in (report, summarize(rows)['coding']):
            self.assertEqual({name: metrics[name] for name in STATUS_NAMES},
                             dict.fromkeys(STATUS_NAMES, 1))
            self.assertEqual(sum(metrics[name] for name in STATUS_NAMES), metrics['attempted'])
            self.assertEqual(metrics['pass_at_1_with_exclusions'], 1 / 7)
            self.assertEqual(metrics['pass_at_1_without_exclusions'], 1 / 10)

    def test_legacy_status_inference_and_empty_denominators(self):
        old = [{'task': f'code_{i}', **outcome} for i, outcome in enumerate((
            {'score': {'functional_pass': True}},
            {'score': {'execution': {'timeout': True, 'returncode': 137}}},
            {'score': {'execution': {'returncode': 137}}},
            {'finish_reason': 'length', 'score': {'execution': {'timeout': True}}},
            {'error': 'transport failed'},
            {'score': {'functional_pass': False}},
            {'score': {'execution': {'returncode': 1, 'stderr': traceback_for('MemoryError')}}},
        ))]
        summary = summarize(old)
        metrics = summary['coding']
        self.assertEqual({name: metrics[name] for name in STATUS_NAMES if metrics[name]},
                         {'pass': 1, 'timeout_wall': 1, 'infra_error': 1,
                          'truncated': 1, 'oom': 1, 'unknown': 2})
        self.assertEqual(metrics['pass_at_1_with_exclusions'], 1 / 5)
        self.assertEqual(metrics['pass_at_1_without_exclusions'], 1 / 7)
        self.assertIsNone(summary['agents']['pass_at_1_without_exclusions'])
        self.assertIsNone(summary['agents']['pass_at_1_without_exclusions_wilson_95'])
        excluded = summarize([{'task': 'code_a', 'error': 'transport failed'}])['coding']
        self.assertIsNone(excluded['pass_at_1_with_exclusions'])
        self.assertIsNone(excluded['pass_at_1_with_exclusions_wilson_95'])
        self.assertEqual(excluded['pass_at_1_without_exclusions'], 0)
        low, high = excluded['pass_at_1_without_exclusions_wilson_95']
        self.assertEqual(low, 0)
        self.assertAlmostEqual(high, 0.793450685622763, delta=1e-12)
