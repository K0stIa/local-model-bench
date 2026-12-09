"""Replay synthetic legacy trace records through the comparison command."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from bench import regrade_humanevalplus


def attempt(task, old_score, content='', finish_reason='stop', repeat=0):
    return {
        'type': 'result', 'task': task, 'model': 'fixture', 'sampling_seed': 42, 'repeat': repeat,
        'finish_reason': finish_reason, 'score': old_score,
        'response': {'choices': [{'message': {'content': content}, 'finish_reason': finish_reason}]},
    }


class HistoricalReplayTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)

    def write_trace(self, name, rows):
        path = self.directory / name
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
        return path

    def test_replay_compares_all_stored_answers_and_reports_each_difference(self):
        first = self.write_trace('first.jsonl', [
            {'type': 'manifest', 'suite': 'humanevalplus',
             'dataset_sha256': {'humanevalplus': regrade_humanevalplus.SHA256},
             'protocol': 'humanevalplus-full-inputs-chat-v1'},
            attempt('HumanEval/163', {
                'functional_pass': False, 'strict_pass': False, 'input_cases': 2,
                'execution': {'returncode': 137, 'wall_s': 60.04, 'timeout': False},
            }, 'stored first answer'),
            attempt('HumanEval/139', {
                'status': 'wrong_answer', 'functional_pass': False, 'strict_pass': False,
            }, 'stored second answer'),
        ])
        second = self.write_trace('second.jsonl', [
            {'type': 'manifest', 'suite': 'humanevalplus',
             'dataset_sha256': {'humanevalplus': regrade_humanevalplus.SHA256},
             'protocol': 'humanevalplus-full-inputs-chat-differential-v2'},
            attempt('HumanEval/163', {
                'status': 'truncated', 'functional_pass': False, 'strict_pass': False,
            }, 'stored third answer', finish_reason='length', repeat=1),
            {'type': 'result', 'task': 'HumanEval/0', 'error': 'synthetic transport failure'},
            {'type': 'stop', 'reason': 'error_requires_inspection'},
        ])
        pass_score = {'status': 'pass', 'functional_pass': True, 'strict_pass': True}
        wrong_score = {'status': 'wrong_answer', 'functional_pass': False, 'strict_pass': False}
        with (patch.object(regrade_humanevalplus, 'grade', side_effect=(
                  dict(pass_score, reference_cache_key='fixture-key'), wrong_score, pass_score,
              )) as grade,
              contextlib.redirect_stdout(io.StringIO()) as output):
            self.assertEqual(regrade_humanevalplus.main([str(first), str(second)]), 0)
        self.assertEqual([call.args[1]['content'] for call in grade.call_args_list],
                         ['stored first answer', 'stored second answer', 'stored third answer'])
        difference, missing, summary = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(difference['type'], 'difference')
        self.assertEqual((difference['file'], difference['line'], difference['task']), (str(first), 2, 'HumanEval/163'))
        self.assertEqual(difference['old']['status'], 'timeout_cpu')
        self.assertEqual(difference['old']['execution']['returncode'], 137)
        self.assertEqual(difference['new']['status'], 'pass')
        self.assertEqual(difference['new']['reference_cache_key'], 'fixture-key')
        self.assertEqual(missing['type'], 'without_answer')
        self.assertEqual(summary, {'type': 'summary', 'compared': 3, 'changed': 1,
                                   'without_answer': 1, 'new_infra_errors': 0})

    def test_replay_preserves_infrastructure_errors_even_for_length_finishes(self):
        failure = {'status': 'infra_error', 'functional_pass': False, 'strict_pass': False,
                   'execution': {'status_reason': 'reference_failed'}}
        trace = self.write_trace('fixture.jsonl', [
            attempt('HumanEval/139', failure, finish_reason='length'),
        ])
        with (patch.object(regrade_humanevalplus, 'grade', return_value=failure),
              contextlib.redirect_stdout(io.StringIO()) as output):
            self.assertEqual(regrade_humanevalplus.main([str(trace)]), 1)
        error, summary = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(error['type'], 'infra_error')
        self.assertEqual(error['new']['execution']['status_reason'], 'reference_failed')
        self.assertEqual(summary['new_infra_errors'], 1)

    def test_replay_exit_codes_for_zero_comparisons_invalid_trace_and_usage(self):
        empty = self.write_trace('empty.jsonl', [])
        invalid = self.write_trace('invalid.jsonl', [{'type': 'manifest', 'suite': 'humaneval'}])
        with (patch.object(regrade_humanevalplus, 'grade') as grade,
              contextlib.redirect_stdout(io.StringIO()) as output,
              contextlib.redirect_stderr(io.StringIO())):
            self.assertEqual(regrade_humanevalplus.main([str(empty)]), 1)
            self.assertEqual(json.loads(output.getvalue())['compared'], 0)
            for args, code in (([str(invalid)], 1), ([], 2)):
                with self.subTest(args=args), self.assertRaises(SystemExit) as error:
                    regrade_humanevalplus.main(args)
                self.assertEqual(error.exception.code, code)
        grade.assert_not_called()

    def test_replay_rejects_a_different_suite_or_dataset(self):
        for manifest in ({'suite': 'humaneval'}, {'dataset_sha256': {'humanevalplus': 'different'}}):
            with self.subTest(manifest=manifest):
                trace = self.write_trace('fixture.jsonl', [dict(manifest, type='manifest')])
                with self.assertRaisesRegex(ValueError, r'HumanEval\+'):
                    regrade_humanevalplus.compare([trace], self.fail)
