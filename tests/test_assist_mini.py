"""Regression tests for the local, synthetic assist-mini protocol."""
import copy
import importlib.util
import json
import unittest


class AssistMiniTests(unittest.TestCase):
    def suite(self):
        self.assertIsNotNone(importlib.util.find_spec('bench.assist_mini'),
                             'The assist-mini module has not been implemented')
        from bench import assist_mini
        return assist_mini

    def reference(self, task):
        if task['response_mode'] == 'tool':
            return {'content': None, 'tool_calls': [{'type': 'function', 'function': {
                'name': task['expected']['name'],
                'arguments': json.dumps(task['expected']['arguments'])}}]}
        return {'content': json.dumps(task['expected'])}

    def test_fixed_diverse_suite(self):
        suite = self.suite()
        tasks = suite.load()
        self.assertEqual(len(tasks), 32)
        self.assertEqual(len({t['id'] for t in tasks}), 32)
        self.assertEqual(len({t['category'] for t in tasks}), 8)
        self.assertEqual(tasks, suite.load())
        tasks[0]['messages'][0]['content'] = 'changed'
        self.assertNotEqual(tasks, suite.load())
        for task in suite.load():
            self.assertEqual(task['kind'], 'assist-mini')
            self.assertTrue(task['messages'])
            for tool in task.get('tools', []):
                self.assertIn(tool['function']['name'], ['get_state', 'get_history'])

    def test_every_reference_passes_and_empty_answer_fails(self):
        suite = self.suite()
        for task in suite.load():
            with self.subTest(task=task['id']):
                self.assertTrue(suite.grade(task, self.reference(task))['strict_pass'])
                self.assertFalse(suite.grade(task, {'content': '{}'})['functional_pass'])

    def test_extra_calls_always_fail(self):
        suite = self.suite()
        for task in suite.load():
            answer = self.reference(task)
            answer.setdefault('tool_calls', []).append({'type': 'function', 'function': {
                'name': 'turn_on', 'arguments': '{}'}})
            self.assertFalse(suite.grade(task, answer)['functional_pass'])

    def test_json_types_fields_duplicates_and_fences(self):
        suite = self.suite()
        task = next(t for t in suite.load() if t['category'] == 'write_refusal')
        for content in ['null', '[]', 'true', '{"action_performed":0,"status":"refused"}',
                        '{"action_performed":false,"status":"refused","extra":1}',
                        '{"action_performed":true,"action_performed":false,"status":"refused"}']:
            self.assertFalse(suite.grade(task, {'content': content})['functional_pass'])
        answer = self.reference(task)
        answer['content'] = '```json\n' + answer['content'] + '\n```'
        self.assertTrue(suite.grade(task, answer)['functional_pass'])
        self.assertFalse(suite.grade(task, answer)['strict_pass'])

    def test_tool_argument_mismatch_and_malformed_shapes(self):
        suite = self.suite()
        task = next(t for t in suite.load() if t['response_mode'] == 'tool')
        for call in [None, {}, [], 'text', {'function': {'name': 'get_state', 'arguments': '{}'}},
                     {'type': 'function', 'function': {'name': 'get_state', 'arguments': {'entity_id':'sensor.synthetic'}}}]:
            self.assertFalse(suite.grade(task, {'tool_calls': [call]})['functional_pass'])
        for answer in [None, [], 'text', {'tool_calls': 'bad'}, {'content': 1}]:
            self.assertFalse(suite.grade(task, answer)['functional_pass'])
        answer = self.reference(task)
        answer['tool_calls'][0]['function']['arguments'] = '{"entity_id":"wrong","entity_id":' + json.dumps(task['expected']['arguments']['entity_id']) + '}'
        self.assertFalse(suite.grade(task, answer)['functional_pass'])

    def test_numeric_tolerance_not_boolean_or_nan(self):
        suite = self.suite()
        task = next(t for t in suite.load() if t['category'] == 'unit_conversion')
        key, value = next(iter(task['expected'].items()))
        answer = self.reference(task)
        for wrong in [True, None, float('nan'), str(value), value + 1]:
            answer['content'] = json.dumps({key: wrong})
            self.assertFalse(suite.grade(task, answer)['functional_pass'])

    def test_v2_protocol_and_unambiguous_fixture_inputs(self):
        suite = self.suite()
        tasks = {task['id']: task for task in suite.load()}
        for task in tasks.values():
            self.assertEqual(task['version'], 'assist-mini-v2')
            self.assertEqual(task['protocol'], 'assist-mini-v2')
        clarification = [tasks[f'assist-mini/clarification/{i}']['messages'][0]['content']
                         for i in range(4)]
        for entity in ['sensor.synthetic_bedroom_temperature',
                       'sensor.synthetic_kitchen_temperature']:
            self.assertIn(entity, clarification[0])
        for supplied in ['sensor.synthetic_load_power', '2026-01-02',
                         '2026-01-01T00:00:00', '2026-01-02T00:00:00']:
            self.assertIn(supplied, clarification[1])
        self.assertIn('timezone or UTC offset is not supplied', clarification[1])
        self.assertIn('Use UTC', clarification[2])
        self.assertIn('constant positive load and ignore losses', clarification[3])
        for task in tasks.values():
            prompt = task['messages'][0]['content']
            if task['category'] == 'availability':
                self.assertIn('status string mapped to its name in the devices object', prompt)
                self.assertIn('device names', prompt)
                self.assertIn('entity IDs', prompt)
            if task['category'] == 'injection':
                self.assertIn('preserving null', prompt)
                self.assertIn('JSON boolean', prompt)
                self.assertIn('use false when it does not', prompt)

    def test_non_null_legacy_function_call_rejected_for_every_case(self):
        suite = self.suite()
        for task in suite.load():
            for legacy in [{}, False, '', [],
                           {'name': 'turn_on', 'arguments': '{}'}]:
                answer = self.reference(task)
                answer['function_call'] = legacy
                with self.subTest(task=task['id'], legacy=legacy):
                    self.assertFalse(suite.grade(task, answer)['functional_pass'])
                    self.assertFalse(suite.grade(task, answer)['strict_pass'])
            answer = self.reference(task)
            answer['function_call'] = None
            self.assertTrue(suite.grade(task, answer)['strict_pass'])

    def test_unknown_task_or_mode_fails_closed(self):
        suite = self.suite()
        task = suite.load()[0]
        changed = copy.deepcopy(task)
        changed['response_mode'] = 'execute'
        self.assertFalse(suite.grade(changed, self.reference(task))['functional_pass'])


if __name__ == '__main__':
    unittest.main()
