import unittest

from bench import humanevalplus
from bench.aggregate_comparison import summarize
from bench.status import Status, candidate_execution, result_status
from scripts import audit_independent


class ReferenceExecutionReportingTests(unittest.TestCase):
    def setUp(self):
        self.timeout = dict(status='timeout_wall', passed=False, timeout=True,
                            returncode=-9, wall_s=90, stderr='reference diagnostics')
        _, self.nested = humanevalplus._reference_failure('reference_failed', self.timeout)
        self.flattened = dict(self.timeout, status='infra_error', status_reason='reference_failed',
                              reference_status='timeout_wall')

    def test_reference_evidence_is_nested_without_changing_process_result(self):
        self.assertEqual(self.nested, dict(status=Status.INFRA_ERROR, passed=False,
                                          status_reason='reference_failed', reference=self.timeout))
        self.assertIsNot(self.nested['reference'], self.timeout)
        passed = dict(status='pass', passed=True, stderr='sandbox log')
        score, failure = humanevalplus._reference_failure('reference_not_ready', passed, 'invalid payload')
        self.assertIsNone(score)
        self.assertFalse(failure['passed'])
        self.assertEqual(failure['stderr'], 'invalid payload')
        self.assertEqual(failure['reference'], passed)
        _, failure = humanevalplus._reference_failure('reference_not_ready', detail='cache unavailable')
        self.assertNotIn('reference', failure)
        self.assertEqual(failure['stderr'], 'cache unavailable')

    def test_both_trace_shapes_exclude_reference_timeouts_and_resource_exits(self):
        rows = []
        group = audit_independent.TraceGroup()
        cases = [(self.flattened, 'infra_error'), (self.nested, 'infra_error'),
                 (dict(self.timeout, stderr='candidate diagnostics'), 'timeout_wall')]
        for index, (execution, status) in enumerate(cases):
            row = dict(task=f'HumanEval/{index}', finish_reason='stop',
                       response={'choices': [{'message': {}, 'finish_reason': 'stop'}]},
                       score=dict(functional_pass=False, strict_pass=False, input_cases=1,
                                  execution=execution))
            self.assertEqual(result_status(row), status)
            attempt = audit_independent.read_attempt(row, 'fixture')
            self.assertEqual(attempt.status, status)
            self.assertEqual(candidate_execution(row['score']), execution if index == 2 else {})
            group.attempts[(row['task'], 42, 0)] = attempt
            rows.append(row)

        metrics = summarize(rows)['humaneval']
        self.assertEqual(metrics['execution_timeouts'], 1)
        self.assertEqual(metrics['infra_error'], 2)
        independent = audit_independent.summarize('humanevalplus', group)
        self.assertEqual(independent['infra_error'], 2)
        self.assertEqual([entry['task'] for entry in independent['resource_limit_exits']], ['HumanEval/2'])


if __name__ == '__main__':
    unittest.main()
