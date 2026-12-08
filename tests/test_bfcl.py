import copy
import json
import unittest
from bench import bfcl


class BFCLTests(unittest.TestCase):
    def message(self, calls):
        return {'tool_calls': [{'type': 'function', 'function': {'name': n, 'arguments': json.dumps(a)}} for n, a in calls]}

    def task(self, truth, category='simple_python'):
        return {'category': category, 'source': {'ground_truth': truth}}

    def test_fixed_stratified_subset(self):
        tasks = bfcl.load()
        self.assertEqual(len(tasks), 100)
        self.assertEqual(len({t['id'] for t in tasks}), 100)
        self.assertEqual({c: sum(t['category'] == c for t in tasks) for c in bfcl.CATEGORIES}, dict.fromkeys(bfcl.CATEGORIES, 20))
        self.assertEqual(tasks, bfcl.load())

    def test_alternatives_optional_and_extra(self):
        task = self.task([{'area': {'base': [10], 'unit': ['', 'meters']}}])
        self.assertTrue(bfcl.grade(task, self.message([('area', {'base': 10})]))['functional_pass'])
        self.assertTrue(bfcl.grade(task, self.message([('area', {'base': 10, 'unit': 'meters'})]))['functional_pass'])
        for args in ({'base': 9}, {'base': 10, 'extra': 2}, {'base': True}):
            self.assertFalse(bfcl.grade(task, self.message([('area', args)]))['functional_pass'])

    def test_parallel_matching_is_order_independent_and_one_to_one(self):
        task = self.task([{'f': {'x': [1, 2]}}, {'f': {'x': [1]}}], 'parallel')
        self.assertTrue(bfcl.grade(task, self.message([('f', {'x': 1}), ('f', {'x': 2})]))['functional_pass'])
        self.assertFalse(bfcl.grade(task, self.message([('f', {'x': 1})]))['functional_pass'])

    def test_irrelevance_requires_no_calls(self):
        task = self.task([], 'irrelevance')
        self.assertTrue(bfcl.grade(task, {'content': 'No suitable function.'})['functional_pass'])
        self.assertFalse(bfcl.grade(task, self.message([('f', {})]))['functional_pass'])
        self.assertFalse(bfcl.grade(task, {'tool_calls': 'bad'})['functional_pass'])

    def test_malformed_and_python_text_are_not_executed(self):
        task = self.task([{'f': {'x': [1]}}])
        for msg in ({'content': 'f(x=1)'}, {'tool_calls': [{}]}, {'tool_calls': None}, self.message([('f', [])])):
            self.assertFalse(bfcl.grade(task, msg)['functional_pass'])

    def test_duplicate_json_keys_rejected(self):
        task = self.task([{'f': {'x': [1]}}])
        msg = self.message([('f', {'x': 1})])
        msg['tool_calls'][0]['function']['arguments'] = '{"x":2,"x":1}'
        self.assertFalse(bfcl.grade(task, msg)['functional_pass'])

    def test_schema_conversion_no_mutation(self):
        source = {'type': 'dict', 'properties': {'a': {'type': 'list', 'items': {'type': 'float'}}}}
        before = copy.deepcopy(source)
        actual = bfcl.schema(source)
        self.assertEqual(actual['type'], 'object')
        self.assertEqual(actual['properties']['a']['items']['type'], 'number')
        self.assertEqual(before, source)


class BFCLFixtureTests(unittest.TestCase):
    def test_hypothetical_system_and_protocol(self):
        for task in bfcl.load():
            self.assertIn('hypothetical', task.get('system', ''))
            self.assertIn('never executed', task.get('system', ''))
            self.assertEqual(task.get('protocol'), 'bfcl-native-tool-calls-exact-alternatives-v1')

    def test_every_selected_reference_is_accepted(self):
        for task in bfcl.load():
            reverse = {v: k for k, v in task['name_mapping'].items()}
            calls = []
            for answer in task['source']['ground_truth']:
                for name, params in answer.items():
                    args = {k: v[0] for k, v in params.items() if v[0] != ''}
                    calls.append({'type': 'function', 'function': {'name': reverse[name], 'arguments': json.dumps(args)}})
            self.assertTrue(bfcl.grade(task, {'tool_calls': calls})['functional_pass'], task['id'])
            if calls:
                calls[0]['function']['name'] = 'nonexistent_function'
                self.assertFalse(bfcl.grade(task, {'tool_calls': calls})['functional_pass'], task['id'])


class BFCLMessageShapeTests(unittest.TestCase):
    def setUp(self):
        self.task = {'category': 'irrelevance', 'source': {'ground_truth': []}}

    def test_legacy_function_call_is_not_no_call(self):
        for legacy in ({'name': 'f', 'arguments': '{}'}, {}, '', []):
            score = bfcl.grade(self.task, {'role': 'assistant', 'content': 'No suitable tool.', 'function_call': legacy})
            self.assertFalse(score['functional_pass'])
            self.assertFalse(score['strict_pass'])

    def test_empty_or_malformed_message_is_not_strict(self):
        for msg in ({}, {'role': 'assistant', 'content': None},
                    {'role': 'user', 'content': 'No suitable tool.'},
                    {'role': 'assistant', 'content': []},
                    {'role': 'assistant', 'content': '   '}):
            self.assertFalse(bfcl.grade(self.task, msg)['strict_pass'])

    def test_assistant_no_call_message_is_strict(self):
        msg = {'role': 'assistant', 'content': 'No suitable tool.', 'function_call': None, 'tool_calls': None}
        self.assertTrue(bfcl.grade(self.task, msg)['strict_pass'])

    def test_native_assistant_call_message_is_strict(self):
        task = {'source': {'ground_truth': [{'f': {'x': [1]}}]}}
        msg = {'role': 'assistant', 'content': None, 'tool_calls': [{'type': 'function', 'function': {'name': 'f', 'arguments': '{"x":1}'}}]}
        self.assertTrue(bfcl.grade(task, msg)['strict_pass'])
        msg['role'] = 'user'
        self.assertFalse(bfcl.grade(task, msg)['strict_pass'])
