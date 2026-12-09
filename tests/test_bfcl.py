import contextlib
import copy
import hashlib
import io
import json
import os
import random
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from bench import bfcl, bfcl_regrade
from bench.__main__ import main as bench_main

def native_message(calls):
    return {'role': 'assistant', 'content': 'No suitable function.' if not calls else None,
            'tool_calls': [{'type': 'function', 'function': {'name': n, 'arguments': json.dumps(a)}}
                           for n, a in calls]}


def fixture_task(truth, properties, required, category='simple_python', name='f'):
    return {'category': category, 'source': {'ground_truth': truth, 'question': {
        'function': [{'name': name, 'parameters': {'properties': properties, 'required': required}}],
    }}}


def reference_calls(task):
    def arguments(params):
        return {key: value(next(a for a in alternatives if a != ''))
                for key, alternatives in params.items() if any(a != '' for a in alternatives)}

    def value(answer):
        # The pinned checker stores dict fields as alternatives, including inside lists.
        if isinstance(answer, dict):
            return arguments(answer)
        if isinstance(answer, list):
            return [value(item) for item in answer]
        return answer

    return [(name, arguments(params)) for answer in task['source']['ground_truth']
            for name, params in answer.items()]


def reference_message(task):
    reverse = {original: name for name, original in task['name_mapping'].items()}
    return native_message([(reverse[name], args) for name, args in reference_calls(task)])


class BFCLTests(unittest.TestCase):
    def test_fixed_stratified_subset(self):
        tasks = bfcl.load()
        self.assertEqual(len(tasks), 100)
        self.assertEqual(len({t['id'] for t in tasks}), 100)
        self.assertEqual({c: sum(t['category'] == c for t in tasks) for c in bfcl.CATEGORIES}, dict.fromkeys(bfcl.CATEGORIES, 20))
        self.assertEqual(tasks, bfcl.load())

    def test_shipped_schemas_have_items_for_every_array(self):
        # subset.jsonl ships exactly 100 tasks, so selecting 100 with seed 42 checks the same tasks.
        tasks = bfcl.load()
        self.assertEqual(len(tasks), 100)
        functions = [(task['id'], function) for task in tasks
                     for function in task['source']['question']['function']]
        self.assertEqual(len(functions), 175)
        for task_id, function in functions:
            for param, schema in function['parameters']['properties'].items():
                if schema['type'] in ('array', 'tuple'):
                    with self.subTest(task=task_id, function=function['name'], param=param):
                        self.assertIsInstance(schema.get('items'), dict)
                        self.assertIn('type', schema['items'])

    def test_multiple_checks_count_before_unadvertised_name(self):
        task = fixture_task([{'f.original': {}}], {}, [], 'multiple', name='f.original')
        task['name_mapping'] = {'f_original': 'f.original'}
        for names, label in (
            (['f.original'], 'simple_function_checker:wrong_func_name'),
            (['f.original', 'f_original'], 'multiple_function_checker:wrong_count'),
            (['f_original', 'f.original'], 'multiple_function_checker:wrong_count'),
        ):
            with self.subTest(names=names):
                score = bfcl.grade(task, native_message([(name, {}) for name in names]))
                self.assertEqual(score['status'], 'wrong_answer')
                self.assertFalse(score['functional_pass'])
                self.assertEqual(score['official_ast_error']['type'], label)
                if names == ['f.original']:
                    self.assertFalse(score['adapted_pass'])

    def test_missing_array_items_is_explicit_task_data_failure(self):
        for schema in ({'type': 'array'}, {'type': 'tuple'},
                       {'type': 'array', 'items': {}}, {'type': 'tuple', 'items': None}):
            with self.subTest(schema=schema):
                task = fixture_task([{'f': {'x': [[1]]}}], {'x': schema}, ['x'], 'parallel')
                score = bfcl.grade(task, native_message([('f', {'x': [1]})]))
                self.assertFalse(score['functional_pass'])
                self.assertEqual(score['status'], 'infra_error')
                self.assertEqual(score['official_ast_error']['type'], 'task_data_error:missing_array_items')
                self.assertIn("'x'", score['official_ast_error']['details'][0])
                self.assertEqual(score['status_reason'], 'missing_array_items')

    def test_unused_and_nested_schemas_do_not_access_items(self):
        task = fixture_task([{'f': {'x': [[[1]]], 'optional': ['']}}], {
            'x': {'type': 'array', 'items': {'type': 'tuple'}},
            'optional': {'type': 'tuple'},
        }, ['x'], 'multiple')
        task['source']['question']['function'].extend(
            fixture_task([], {'x': {'type': 'array'}}, ['x'], name='unused')['source']['question']['function'])
        score = bfcl.grade(task, native_message([('f', {'x': [[1]]})]))
        self.assertTrue(score['functional_pass'], score)
        self.assertNotIn('status_reason', score)

    def test_missing_source_has_distinct_status_reason(self):
        score = bfcl.grade({'category': 'simple_python'}, native_message([('f', {})]))
        self.assertEqual(score['status'], 'infra_error')
        self.assertEqual(score['status_reason'], 'task_data_error')

    def test_parallel_unadvertised_name_uses_upstream_outer_error(self):
        for category in ('parallel', 'parallel_multiple'):
            with self.subTest(category=category):
                task = fixture_task([{'f.original': {'x': [1]}}], {'x': {'type': 'integer'}},
                                    ['x'], category, 'f.original')
                task['name_mapping'] = {'f_original': 'f.original'}
                for name in ('unknown', 'f.original'):
                    score = bfcl.grade(task, native_message([(name, {'x': 1})]))
                    self.assertEqual(score['status'], 'wrong_answer')
                    self.assertEqual(score['official_ast_error']['type'],
                                     'parallel_function_checker_no_order:cannot_find_match')
                    self.assertFalse(score['adapted_pass'])
                score = bfcl.grade(task, native_message([('unknown', {}), ('f_original', {'x': 1})]))
                self.assertEqual(score['official_ast_error']['type'],
                                 'parallel_function_checker_no_order:wrong_count')

    def test_alternatives_optional_and_extra(self):
        task = fixture_task([{'area': {'base': [10], 'unit': ['', 'meters'], 'label': ['A']}}],
                            {'base': {'type': 'integer'}, 'unit': {'type': 'string'},
                             'label': {'type': 'string'}, 'offset': {'type': 'integer'}},
                            ['base'], name='area')
        for args in ({'base': 10, 'label': 'A'}, {'base': 10, 'label': 'A', 'unit': 'meters'}):
            self.assertTrue(bfcl.grade(task, native_message([('area', args)]))['official_ast_pass'])
        for args, error in (({'label': 'A'}, 'missing_required'),
                            ({'base': 10}, 'missing_optional'),
                            ({'base': 10, 'label': 'A', 'offset': 1}, 'unexpected_param'),
                            ({'base': 9, 'label': 'A'}, 'value_error')):
            with self.subTest(args=args):
                score = bfcl.grade(task, native_message([('area', args)]))
                self.assertFalse(score['official_ast_pass'])
                self.assertIn(error, score['official_ast_error']['type'])

    def test_parameter_types_int_to_float_but_not_float_to_int_or_bool(self):
        for schema_type, reference, value, expected in (
            ('float', 1.0, 1, True), ('float', 1.0, 1.0, True),
            ('float', 1.0, True, False), ('integer', 1, 1.0, False),
            ('integer', 1, True, False), ('boolean', True, 1, False),
        ):
            with self.subTest(schema_type=schema_type, value=value):
                task = fixture_task([{'f': {'x': [reference]}}], {'x': {'type': schema_type}}, ['x'])
                score = bfcl.grade(task, native_message([('f', {'x': value})]))
                self.assertEqual(score['official_ast_pass'], expected)
                if not expected:
                    self.assertIn('type_error', score['official_ast_error']['type'])

    def test_string_reference_variable_for_integer_parameter(self):
        task = fixture_task([{'f': {'x': ['saved_count']}}], {'x': {'type': 'integer'}}, ['x'])
        self.assertTrue(bfcl.grade(task, native_message([('f', {'x': 'saved_count'})]))['official_ast_pass'])
        score = bfcl.grade(task, native_message([('f', {'x': 'SAVED_COUNT'})]))
        self.assertFalse(score['official_ast_pass'])
        self.assertEqual(score['official_ast_error']['type'], 'value_error:others')

    def test_integer_array_rejects_float_items_and_reversed_order(self):
        task = fixture_task([{'f': {'x': [[1, 2]]}}],
                            {'x': {'type': 'array', 'items': {'type': 'integer'}}}, ['x'])
        self.assertTrue(bfcl.grade(task, native_message([('f', {'x': [1, 2]})]))['official_ast_pass'])
        for value, error in (([1.0, 2], 'type_error:nested'), ([2, 1], 'value_error:list/tuple')):
            with self.subTest(value=value):
                score = bfcl.grade(task, native_message([('f', {'x': value})]))
                self.assertFalse(score['official_ast_pass'])
                self.assertEqual(score['official_ast_error']['type'], error)

    def test_tuple_schema_accepts_native_array(self):
        task = fixture_task([{'f': {'x': [['north', 'south']]}}],
                            {'x': {'type': 'tuple', 'items': {'type': 'string'}}}, ['x'])
        self.assertTrue(bfcl.grade(task, native_message([('f', {'x': ['north', 'south']})]))['official_ast_pass'])
        score = bfcl.grade(task, native_message([('f', {'x': 'north, south'})]))
        self.assertFalse(score['official_ast_pass'])
        self.assertEqual(score['official_ast_error']['type'], 'type_error:simple')

    def test_dict_parameter_checks_missing_unexpected_and_optional_keys(self):
        task = fixture_task([{'f': {'x': [{'size': [2], 'unit': ['', 'm']}]}}],
                            {'x': {'type': 'dict'}}, ['x'])
        for value in ({'size': 2}, {'size': 2, 'unit': 'm'}):
            with self.subTest(value=value):
                self.assertTrue(bfcl.grade(task, native_message([('f', {'x': value})]))['official_ast_pass'])
        for value in ({'unit': 'm'}, {'size': 2, 'extra': 1}):
            with self.subTest(value=value):
                score = bfcl.grade(task, native_message([('f', {'x': value})]))
                self.assertFalse(score['official_ast_pass'])
                self.assertEqual(score['official_ast_error']['type'], 'value_error:dict_key')

    def test_huge_integer_for_float_reports_argument_range(self):
        task = fixture_task([{'f': {'x': [1.0]}}], {'x': {'type': 'float'}}, ['x'])
        score = bfcl.grade(task, native_message([('f', {'x': 10 ** 400})]))
        self.assertFalse(score['official_ast_pass'])
        self.assertEqual(score['official_ast_error']['type'], 'argument_range')
        self.assertEqual(score['status'], 'wrong_answer')

    def test_string_normalization_drives_functional_and_strict_pass(self):
        task = fixture_task([{'f': {'x': ['New York, NY']}}], {'x': {'type': 'string'}}, ['x'])
        score = bfcl.grade(task, native_message([('f', {'x': 'NEW-YORK.NY'})]))
        self.assertTrue(score['official_ast_pass'])
        self.assertFalse(score['adapted_pass'])
        self.assertTrue(score['functional_pass'])
        self.assertTrue(score['strict_pass'])
        self.assertEqual(score['status'], 'pass')
        self.assertIsNone(score['official_ast_error'])

    def test_optional_array_of_dicts_rejects_non_dict_items(self):
        task = fixture_task([{'f': {'x': ['', [{'name': ['Alice']}]]}}],
                            {'x': {'type': 'array', 'items': {'type': 'dict'}}}, [])
        score = bfcl.grade(task, native_message([('f', {'x': ['Alice']})]))
        self.assertFalse(score['official_ast_pass'])
        self.assertEqual(score['status'], 'wrong_answer')

    def test_parallel_calls_match_in_either_order_with_exact_cardinality(self):
        task = fixture_task([{'f': {'x': [1]}}, {'f': {'x': [2]}}],
                            {'x': {'type': 'integer'}}, ['x'], 'parallel')
        calls = [('f', {'x': 1}), ('f', {'x': 2})]
        for order in (calls, calls[::-1]):
            self.assertTrue(bfcl.grade(task, native_message(order))['official_ast_pass'])
        for invalid in (calls[:1], calls + calls[:1], calls[:1] * 2):
            self.assertFalse(bfcl.grade(task, native_message(invalid))['official_ast_pass'])

    def test_parallel_multiple_matches_different_functions_in_reverse_order(self):
        task = fixture_task([{'f': {'x': [1]}}, {'g': {'y': ['two']}}],
                            {'x': {'type': 'integer'}}, ['x'], 'parallel_multiple')
        task['source']['question']['function'].append({
            'name': 'g', 'parameters': {'properties': {'y': {'type': 'string'}}, 'required': ['y']},
        })
        score = bfcl.grade(task, native_message([('g', {'y': 'two'}), ('f', {'x': 1})]))
        self.assertTrue(score['official_ast_pass'])

    def test_parallel_overlapping_alternatives_keep_upstreams_greedy_match(self):
        task = fixture_task([{'f': {'x': [1, 2]}}, {'f': {'x': [1]}}],
                            {'x': {'type': 'integer'}}, ['x'], 'parallel')
        calls = [('f', {'x': 1}), ('f', {'x': 2})]
        score = bfcl.grade(task, native_message(calls))
        self.assertTrue(score['adapted_pass'])
        self.assertFalse(score['official_ast_pass'])
        self.assertFalse(score['functional_pass'])
        self.assertEqual(score['status'], 'wrong_answer')
        self.assertIn('cannot_find_match', score['official_ast_error']['type'])
        self.assertTrue(bfcl.grade(task, native_message(calls[::-1]))['official_ast_pass'])

    def test_irrelevance_requires_no_calls(self):
        task = fixture_task([], {}, [], 'irrelevance')
        self.assertTrue(bfcl.grade(task, {'content': 'No suitable function.'})['official_ast_pass'])
        self.assertFalse(bfcl.grade(task, native_message([('f', {})]))['official_ast_pass'])
        self.assertFalse(bfcl.grade(task, {'tool_calls': 'bad'})['official_ast_pass'])

    def test_irrelevance_decode_rule_empty_string_passes_and_empty_object_is_a_call(self):
        task = fixture_task([], {}, [], 'irrelevance')
        for arguments, passes in (('', True), ('{}', False), ('   ', True), ('null', True)):
            with self.subTest(arguments=arguments):
                message = native_message([('f', {})])
                message['tool_calls'][0]['function']['arguments'] = arguments
                score = bfcl.grade(task, message)
                self.assertEqual(score['official_ast_pass'], passes, score)
                if not arguments.strip():
                    self.assertEqual(score['official_ast_note'], 'undecodable_arguments_counted_as_no_call')
                elif arguments == 'null':
                    self.assertEqual(score['official_ast_note'], 'non_object_arguments_counted_as_no_call')
                else:
                    self.assertNotIn('official_ast_note', score)
        for arguments in ('[' * 100000, '{"x": ' + '1' * 5000 + '}'):  # any json.loads exception
            with self.subTest(arguments=arguments[:12]):
                message = native_message([('f', {})])
                message['tool_calls'][0]['function']['arguments'] = arguments
                self.assertTrue(bfcl.grade(task, message)['official_ast_pass'])
        for arguments in (None, 5, {}):  # not strings: stricter than upstream, a format error
            message = native_message([('f', {})])
            message['tool_calls'][0]['function']['arguments'] = arguments
            self.assertEqual(bfcl.grade(task, message)['status'], 'format_error')

    def test_any_nested_tuple_and_unknown_schema_types(self):
        task = fixture_task([{'f': {'x': ['abc']}}], {'x': {'type': 'any'}}, ['x'])
        task['name_mapping'] = {'f': 'f'}
        self.assertTrue(bfcl.grade(task, native_message([('f', {'x': 'abc'})]))['official_ast_pass'])
        score = bfcl.grade(task, native_message([('f', {'x': 1})]))
        self.assertEqual(score['official_ast_error']['type'], 'type_error:simple')
        nested = fixture_task([{'f': {'x': [[['a', 'b'], ['c']]]}}], {'x': {
            'type': 'array', 'items': {'type': 'tuple', 'items': {'type': 'string'}}}}, ['x'])
        nested['name_mapping'] = {'f': 'f'}
        self.assertTrue(bfcl.grade(nested, native_message([('f', {'x': [['a', 'b'], ['c']]})]))['official_ast_pass'])
        score = bfcl.grade(nested, native_message([('f', {'x': [['a', 'b'], [1]]})]))
        self.assertEqual(score['official_ast_error']['type'], 'value_error:list/tuple')
        weird = fixture_task([{'f': {'x': [1]}}], {'x': {'type': 'weird'}}, ['x'])
        weird['name_mapping'] = {'f': 'f'}
        score = bfcl.grade(weird, native_message([('f', {'x': 1})]))
        self.assertEqual(score['status'], 'unknown')
        self.assertFalse(score['official_ast_pass'])
        self.assertFalse(score['functional_pass'])
        self.assertFalse(score['strict_pass'])
        self.assertTrue(score['adapted_pass'])
        self.assertEqual(score['official_ast_error']['type'], 'checker_exception')
        self.assertIn('KeyError', score['official_ast_error']['details'][0])
        self.assertIn('weird', score['official_ast_error']['details'][0])

    def test_irrelevance_follows_upstream_decode_rule(self):
        # Upstream decodes native tool-call arguments with json.loads; when that raises,
        # its relevance runner counts the response as containing no call.
        task = fixture_task([], {}, [], 'irrelevance')
        broken = native_message([('f', {})])
        broken['tool_calls'][0]['function']['arguments'] = '{"x": '
        score = bfcl.grade(task, broken)
        self.assertTrue(score['official_ast_pass'], score)
        self.assertTrue(score['functional_pass'])
        self.assertEqual(score['status'], 'pass')
        self.assertFalse(score['adapted_pass'])
        self.assertFalse(score['strict_pass'])
        # Duplicate keys and NaN decode upstream (plain json.loads), so the call counts.
        for arguments in ('{"x":1,"x":2}', '{"x": NaN}'):
            with self.subTest(arguments=arguments):
                message = native_message([('f', {})])
                message['tool_calls'][0]['function']['arguments'] = arguments
                self.assertFalse(bfcl.grade(task, message)['official_ast_pass'])
        # Call order must not matter: an unknown name or non-object arguments before
        # the undecodable call still leave upstream with no decoded call.
        task['name_mapping'] = {'f': 'f'}
        for first in (('unknown', {'x': 1}), ('f', [])):
            message = native_message([first, ('f', {})])
            message['tool_calls'][1]['function']['arguments'] = '{"x": '
            for calls in (message['tool_calls'], message['tool_calls'][::-1]):
                with self.subTest(first=first[0], order=calls[0]['function']['name']):
                    self.assertTrue(bfcl.grade(task, dict(message, tool_calls=calls))['official_ast_pass'])
        relevant = fixture_task([{'f': {'x': [1]}}], {'x': {'type': 'integer'}}, ['x'])
        score = bfcl.grade(relevant, broken)
        self.assertFalse(score['official_ast_pass'])
        self.assertEqual(score['status'], 'format_error')

    def test_adapted_grader_exception_is_recorded(self):
        task = fixture_task([{'f': {'x': [1]}}], {'x': {'type': 'integer'}}, ['x'])
        task['name_mapping'] = {'f': 'f'}
        with patch('bench.bfcl._all_match', side_effect=TypeError('boom')):
            score = bfcl.grade(task, native_message([('f', {'x': 1})]))
        self.assertEqual(score['adapted_error'], 'TypeError')
        self.assertFalse(score['adapted_pass'])
        self.assertTrue(score['official_ast_pass'])

    def test_malformed_and_python_text_are_not_executed(self):
        task = fixture_task([{'f': {'x': [1]}}], {'x': {'type': 'integer'}}, ['x'])
        for msg in ({'content': 'f(x=1)'}, {'tool_calls': [{}]}, {'tool_calls': None}, native_message([('f', [])])):
            self.assertFalse(bfcl.grade(task, msg)['functional_pass'])

    def test_duplicate_json_keys_rejected(self):
        task = fixture_task([{'f': {'x': [1]}}], {'x': {'type': 'integer'}}, ['x'])
        msg = native_message([('f', {'x': 1})])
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
            self.assertEqual(task.get('protocol'), 'bfcl-native-tool-calls-ast-v3')

    def test_official_ast_accepts_all_100_native_reference_messages(self):
        for task in bfcl.load():
            with self.subTest(task=task['id']):
                score = bfcl.grade(task, reference_message(task))
                self.assertTrue(score['official_ast_pass'], score)
                self.assertTrue(score['functional_pass'])

    def test_sanitized_parallel_multiple_names_restore_original_names(self):
        task = next(t for t in bfcl.load() if t['id'] == 'bfcl_parallel_multiple_96')
        message = reference_message(task)
        first = message['tool_calls'][0]['function']
        self.assertEqual(first['name'], 'library_find_nearby')
        message['tool_calls'].reverse()
        self.assertTrue(bfcl.grade(task, message)['official_ast_pass'])
        first['name'] = 'library.find_nearby'
        score = bfcl.grade(task, message)
        self.assertFalse(score['official_ast_pass'])
        self.assertFalse(score['adapted_pass'])
        self.assertEqual(score['status'], 'wrong_answer')

    def test_corrupted_native_references_report_specific_errors(self):
        tasks = {t['id']: t for t in bfcl.load()}
        task = tasks['bfcl_simple_python_110']
        name, args = reference_calls(task)[0]
        multiple = tasks['bfcl_multiple_155']
        wrong_function = reference_message(multiple)
        call = wrong_function['tool_calls'][0]['function']
        call['name'] = next(other for other in multiple['name_mapping'] if other != call['name'])
        parallel = tasks['bfcl_parallel_128']
        missing_call = reference_message(parallel)
        missing_call['tool_calls'].pop()
        missing_area = {key: value for key, value in args.items() if key != 'area'}

        cases = (
            ('wrong function', multiple, wrong_function, 'simple_function_checker:wrong_func_name'),
            ('missing required parameter', task, native_message([(name, missing_area)]),
             'simple_function_checker:missing_required'),
            ('wrong type', task, native_message([(name, dict(args, area='1800'))]), 'type_error:simple'),
            ('wrong value', task, native_message([(name, dict(args, area=1801))]), 'value_error:others'),
            ('extra call', task, native_message([(name, args)] * 2), 'simple_function_checker:wrong_count'),
            ('missing call', parallel, missing_call, 'parallel_function_checker_no_order:wrong_count'),
        )
        for mutation, task, message, error_type in cases:
            with self.subTest(mutation=mutation):
                score = bfcl.grade(task, message)
                self.assertFalse(score['official_ast_pass'])
                self.assertEqual(score['official_ast_error']['type'], error_type)

    def test_official_ast_rejects_each_corrupted_reference(self):
        for task in bfcl.load():
            with self.subTest(task=task['id']):
                message = reference_message(task)
                calls = message['tool_calls']
                if not calls:
                    message = native_message([(next(iter(task['name_mapping'])), {})])
                else:
                    required = {tool['function']['name']: tool['function']['parameters']['required']
                                for tool in task['tools']}
                    for call in calls:
                        function = call['function']
                        keys = required[function['name']]
                        if keys:
                            args = json.loads(function['arguments'])
                            del args[keys[0]]
                            function['arguments'] = json.dumps(args)
                            break
                    else:
                        function = calls[0]['function']
                        args = json.loads(function['arguments'])
                        if args:
                            args[next(iter(args))] = None
                        else:
                            args['unexpected_argument'] = 1
                        function['arguments'] = json.dumps(args)
                score = bfcl.grade(task, message)
                self.assertFalse(score['functional_pass'], score)
                self.assertEqual(score['status'], 'wrong_answer', score)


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
        task = fixture_task([{'f': {'x': [1]}}], {'x': {'type': 'integer'}}, ['x'])
        msg = {'role': 'assistant', 'content': None, 'tool_calls': [{'type': 'function', 'function': {'name': 'f', 'arguments': '{"x":1}'}}]}
        self.assertTrue(bfcl.grade(task, msg)['strict_pass'])
        msg['role'] = 'user'
        self.assertFalse(bfcl.grade(task, msg)['strict_pass'])


class BFCLRunTests(unittest.TestCase):
    def test_missing_array_items_stops_unattended_bench_run(self):
        task = fixture_task([{'f': {'x': [[1]]}}], {'x': {'type': 'array'}}, ['x'])
        tasks = [dict(task, id=f'fixture-{i}', kind='bfcl', protocol=bfcl.PROTOCOL, messages=[])
                 for i in range(2)]
        response = {'choices': [{'message': native_message([('f', {'x': [1]})]), 'finish_reason': 'stop'}]}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'run.jsonl'
            args = ['bench', 'run', '--endpoint', 'http://127.0.0.1/v1', '--model', 'fixture',
                    '--suite', 'bfcl', '--limit', '2', '--profile', 'profiles/native-default.json',
                    '--output', str(output)]
            with (patch.object(sys, 'argv', args), patch('bench.bfcl.load', return_value=tasks),
                  patch('bench.__main__.ensure_idle', return_value=None),
                  patch('bench.__main__.complete', return_value=response) as complete,
                  contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO())):
                bench_main()
            complete.assert_called_once()
            _, result, stop = map(json.loads, output.read_text().splitlines())
        self.assertEqual(result['score']['status'], 'infra_error')
        self.assertEqual(result['score']['status_reason'], 'missing_array_items')
        self.assertEqual(stop['reason'], 'error_requires_inspection')

    def test_bench_run_stores_raw_verdicts_and_preserves_length_override(self):
        task = next(t for t in bfcl.load() if t['id'] == 'bfcl_simple_python_110')
        message = native_message([('predict_house_price', {
            'area': 1800, 'bathrooms': 2, 'bedrooms': 3, 'location': 'SAN-FRANCISCO',
        })])
        for finish, expected in (('stop', True), ('length', False)):
            with self.subTest(finish=finish), tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / 'results.jsonl'
                response = {'choices': [{'message': message, 'finish_reason': finish}]}
                args = ['bench', 'run', '--endpoint', 'http://127.0.0.1/v1', '--model', 'fixture',
                        '--suite', 'bfcl', '--task', task['id'], '--profile', 'profiles/native-default.json',
                        '--output', str(output)]
                with (patch.object(sys, 'argv', args),
                      patch('bench.__main__.ensure_idle', return_value=None),
                      patch('bench.__main__.complete', return_value=response),
                      contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO())):
                    bench_main()
                manifest, result = map(json.loads, output.read_text().splitlines())
                score = result['score']
                self.assertEqual(manifest['protocol'], 'bfcl-native-tool-calls-ast-v3')
                self.assertEqual(score['protocol'], manifest['protocol'])
                self.assertTrue(score['official_ast_pass'])
                self.assertFalse(score['adapted_pass'])
                self.assertEqual(score['functional_pass'], expected)
                self.assertEqual(score['strict_pass'], expected)
                self.assertEqual(score['status'], 'pass' if expected else 'truncated')

    def test_mock_bench_report_counts_bfcl_checker_exception_as_unknown(self):
        task = next(t for t in bfcl.load() if t['id'] == 'bfcl_simple_python_110')
        task['source']['question']['function'][0]['parameters']['properties']['area']['type'] = 'weird'
        response = {'choices': [{'message': reference_message(task), 'finish_reason': 'stop'}]}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'results.jsonl'
            args = ['bench', 'run', '--endpoint', 'http://127.0.0.1/v1', '--model', 'fixture',
                    '--suite', 'bfcl', '--task', task['id'], '--profile', 'profiles/native-default.json',
                    '--output', str(output)]
            with (patch.object(sys, 'argv', args), patch('bench.bfcl.load', return_value=[task]),
                  patch('bench.__main__.ensure_idle', return_value=None),
                  patch('bench.__main__.complete', return_value=response),
                  contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO())):
                bench_main()
            _, result = map(json.loads, output.read_text().splitlines())
            self.assertEqual(result['score']['status'], 'unknown')
            self.assertEqual(result['score']['official_ast_error']['type'], 'checker_exception')
            self.assertNotIn('error', result)
            with (patch.object(sys, 'argv', ['bench', 'report', str(output)]),
                  contextlib.redirect_stdout(io.StringIO()) as stdout):
                bench_main()
        report = json.loads(stdout.getvalue())
        self.assertEqual(report['attempted'], 1)
        self.assertEqual(report['unknown'], 1)
        self.assertEqual(report['infra_error'], 0)
        self.assertEqual(report['functional'], 0)
        self.assertEqual(report['pass_at_1_denominator_with_exclusions'], 1)


class BFCLUpstreamParityTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('BFCL_UPSTREAM_CHECKER'), 'requires the pinned upstream checker file')
    def test_independent_upstream_checker_on_seeded_cases_and_argument_perturbations(self):
        path = Path(os.environ['BFCL_UPSTREAM_CHECKER'])
        provenance = json.loads((bfcl.ROOT / 'PROVENANCE.json').read_text(encoding='utf-8'))
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                         provenance['ast_checker']['sha256'])
        constants = path.parents[2] / 'constants'

        def unused_converter(*args):
            raise AssertionError('Python parity check called a non-Python converter')

        # Execute the pinned file unchanged. Its Python path needs the real enums,
        # plus a model entry that leaves the already-restored names alone.
        dependencies = {
            'bfcl_eval.constants.enums': runpy.run_path(str(constants / 'enums.py')),
            'bfcl_eval.constants.type_mappings': runpy.run_path(str(constants / 'type_mappings.py')),
            'bfcl_eval.constants.model_config': {
                'MODEL_CONFIG_MAPPING': {'fixture': SimpleNamespace(underscore_to_dot=False)},
            },
            'bfcl_eval.eval_checker.ast_eval.type_convertor.java_type_converter': {
                'java_type_converter': unused_converter,
            },
            'bfcl_eval.eval_checker.ast_eval.type_convertor.js_type_converter': {
                'js_type_converter': unused_converter,
            },
        }
        modules = {}
        for name, exports in dependencies.items():
            module = ModuleType(name)
            module.__dict__.update({k: v for k, v in exports.items() if not k.startswith('__')})
            modules[name] = module
        with patch.dict(sys.modules, modules):
            upstream = runpy.run_path(str(path))

        tasks = bfcl.load()
        rng = random.Random(294)
        cases = []
        for category in bfcl.CATEGORIES:
            if category == 'irrelevance':
                continue
            for task in rng.sample([t for t in tasks if t['category'] == category], 2):
                names = task['name_mapping']
                calls = reference_message(task)['tool_calls']
                variants = [calls, calls[::-1], calls[:-1], calls + calls[:1]]
                first_name = calls[0]['function']['name']
                other_name = next((name for name in names if name != first_name), None)
                if other_name is not None:
                    wrong = native_message([(other_name, {})])['tool_calls']
                    variants.append(wrong + calls[1:])
                if 'parallel' in category:
                    unknown = native_message([('unadvertised_fixture_tool', {})])['tool_calls']
                    variants.extend((unknown + calls[1:], unknown + calls))
                bad_args = copy.deepcopy(calls)
                args = json.loads(bad_args[0]['function']['arguments'])
                args['unexpected_parameter'] = 1
                bad_args[0]['function']['arguments'] = json.dumps(args)
                variants.append(bad_args)
                cases.append((task, variants))

        properties = {'count': {'type': 'integer'}, 'weight': {'type': 'float'}, 'flag': {'type': 'boolean'},
                      'label': {'type': 'string'}, 'order': {'type': 'array', 'items': {'type': 'integer'}},
                      'config': {'type': 'dict'}}
        args = {'count': 1, 'weight': 2.0, 'flag': True, 'label': 'New York, NY',
                'order': [1, 2], 'config': {'limit': 3}}
        truth = {key: [value] for key, value in args.items()}
        truth['config'] = [{'limit': [3]}]
        task = fixture_task([{'f': truth}], properties, list(properties))
        task.update(id='argument-perturbations', name_mapping={'f': 'f'})
        perturbations = ({}, {'count': 1.0}, {'weight': 2}, {'count': True}, {'flag': 1},
                         {'flag': False}, {'label': 'NEW-YORK.NY'}, {'label': 'New York! NY'},
                         {'order': [2, 1]}, {'config': {'limit': 4}})
        cases.append((task, [native_message([('f', dict(args, **change))])['tool_calls']
                             for change in perturbations]))

        for task, variants in cases:
            source = task['source']
            category = task['category']
            for index, variant in enumerate(variants):
                with self.subTest(task=task['id'], variant=index):
                    decoded = [{task['name_mapping'].get(function['name'], function['name']):
                                json.loads(function['arguments'])}
                               for function in (call['function'] for call in variant)]
                    expected = upstream['ast_checker'](
                        source['question']['function'], decoded, source['ground_truth'],
                        upstream['Language'].PYTHON, category, 'fixture',
                    )
                    actual = bfcl.grade(task, dict(native_message([]), tool_calls=variant))
                    self.assertEqual(actual['official_ast_pass'], expected['valid'], actual)
                    if any(call['function']['name'] not in task['name_mapping'] for call in variant):
                        self.assertEqual(actual['official_ast_error']['type'], expected['error_type'])

        task = fixture_task([{'f': {'optional': ['', [1]], 'nested': [[[1]]]}}], {
            'optional': {'type': 'array'},
            'nested': {'type': 'array', 'items': {'type': 'tuple'}},
        }, ['nested'])
        source = task['source']

        def check_upstream(args):
            return upstream['ast_checker'](source['question']['function'], [{'f': args}],
                                           source['ground_truth'], upstream['Language'].PYTHON,
                                           'simple_python', 'fixture')

        omitted = {'nested': [[1]]}
        self.assertTrue(check_upstream(omitted)['valid'])
        self.assertTrue(bfcl.grade(task, native_message([('f', omitted)]))['official_ast_pass'])
        supplied = dict(omitted, optional=[1])
        with self.assertRaisesRegex(KeyError, 'items'):
            check_upstream(supplied)
        self.assertEqual(bfcl.grade(task, native_message([('f', supplied)]))['status_reason'],
                         'missing_array_items')


class BFCLRegradeTests(unittest.TestCase):
    def run_regrade(self, *files):
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for i, records in enumerate(files):
                path = Path(directory) / f'trace-{i}.jsonl'
                path.write_text(''.join(json.dumps(row) + '\n' for row in records), encoding='utf-8')
                paths.append(path)
            return subprocess.run([sys.executable, '-B', '-m', 'bench.bfcl_regrade', *paths],
                                  capture_output=True, text=True, check=False)

    def test_regrade_legacy_and_dual_score_jsonl_reports_both_disagreement_directions(self):
        task = next(t for t in bfcl.load() if t['id'] == 'bfcl_simple_python_110')
        name, args = reference_calls(task)[0]

        def result(model, repeat, changes, score, finish='stop'):
            return {'type': 'result', 'task': task['id'], 'model': model, 'repeat': repeat,
                    'score': score, 'finish_reason': finish, 'response': {'choices': [
                        {'message': native_message([(name, dict(args, **changes))])},
                    ]}}

        run = self.run_regrade(
            [{'type': 'manifest'},
             result('old-model', 0, {'location': 'SAN-FRANCISCO'}, {'functional_pass': False}),
             result('old-model', 1, {}, {'functional_pass': True}),
             result('old-model', 2, {}, {'functional_pass': False}, finish='length'),
             {'type': 'result', 'task': 'code_example'}, {'type': 'stop'}],
            [result('dual-model', 0, {'area': 1800.0}, {'adapted_pass': True, 'functional_pass': False}),
             result('dual-model', 1, {}, {'adapted_pass': True, 'functional_pass': False, 'truncated': True}),
             result('dual-model', 2, {'area': 1800.0}, {'adapted_pass': False, 'functional_pass': False})],
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn('| Truncated | No usable response | Duplicates | Checker exceptions |', run.stdout)
        self.assertIn('| old-model | 2 | 1 | 0 | 0 | 1 | 1 | 0 | 0 | 0 |', run.stdout)
        self.assertIn('| dual-model | 2 | 0 | 1 | 1 | 0 | 1 | 0 | 0 | 0 |', run.stdout)
        self.assertIn('| old-model | bfcl_simple_python_110 | 0 | fail | pass |', run.stdout)
        self.assertIn('| dual-model | bfcl_simple_python_110 | 0 | pass | fail |', run.stdout)
        self.assertIn('Incorrect type', run.stdout)

    def test_regrade_null_finish_reason_falls_back_to_choice(self):
        task = next(t for t in bfcl.load() if t['id'] == 'bfcl_simple_python_110')
        row = {'type': 'result', 'task': task['id'], 'model': 'fixture',
               'score': {'functional_pass': True}, 'response': {'choices': [
                   {'message': reference_message(task), 'finish_reason': 'length'},
               ]}}
        run = self.run_regrade([dict(row, repeat=0, finish_reason=None), dict(row, repeat=1),
                                dict(row, repeat=2, finish_reason='stop')])
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn('| fixture | 1 | 1 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 |', run.stdout)

    def test_regrade_counts_v2_and_v3_recorded_official_ast_drift_separately(self):
        task = next(t for t in bfcl.load() if t['id'] == 'bfcl_simple_python_110')
        row = {'type': 'result', 'task': task['id'], 'model': 'fixture',
               'response': {'choices': [{'message': reference_message(task)}]}}

        def result(repeat, **score):
            return dict(row, repeat=repeat, score={'adapted_pass': True, **score})

        run = self.run_regrade(
            [result(0, official_ast_pass=False),
             result(1, protocol='bfcl-native-tool-calls-ast-v2', official_ast_pass=False)],
            [{'type': 'manifest', 'protocol': bfcl.PROTOCOL},
             result(2, official_ast_pass=False), result(2, official_ast_pass=False),
             result(3, official_ast_pass=True), result(4), result(5, official_ast_pass=0),
             result(6, official_ast_pass=False, truncated=True)],
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn('| Checker exceptions | Official AST drift |', run.stdout)
        self.assertIn('| fixture | 6 | 6 | 0 | 0 | 0 | 1 | 0 | 1 | 0 | 2 |', run.stdout)
        self.assertIn('No disagreements in the supplied traces.', run.stdout)

    def test_regrade_skips_runner_errors_and_empty_choices(self):
        row = {'type': 'result', 'task': 'bfcl_simple_python_110', 'model': 'fixture'}
        run = self.run_regrade([
            dict(row, repeat=0, error='runner stopped'),
            dict(row, repeat=1, response={'choices': []}),
        ])
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn('| fixture | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 0 | 0 |', run.stdout)

    def test_regrade_requires_bfcl_records(self):
        run = self.run_regrade([{'type': 'manifest'}])
        self.assertNotEqual(run.returncode, 0)
        self.assertIn('No BFCL results', run.stderr)

    def test_regrade_reports_both_no_call_notes(self):
        task = next(t for t in bfcl.load() if t['category'] == 'irrelevance')
        rows = []
        for repeat, arguments in enumerate(('bad JSON', 'null')):
            message = native_message([('f', {})])
            message['tool_calls'][0]['function']['arguments'] = arguments
            rows.append({'type': 'result', 'task': task['id'], 'model': 'fixture', 'repeat': repeat,
                         'response': {'choices': [{'message': message}]},
                         'score': {'functional_pass': False}})
        run = self.run_regrade(rows)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn(bfcl.UNDECODABLE_NOTE, run.stdout)
        self.assertIn(bfcl.NON_OBJECT_NOTE, run.stdout)

    def test_regrade_ast_without_adapted_pass_recomputes_adapted_verdict(self):
        task = next(t for t in bfcl.load() if t['id'] == 'bfcl_simple_python_110')
        name, args = reference_calls(task)[0]
        message = native_message([(name, dict(args, location='SAN-FRANCISCO'))])
        row = {'type': 'result', 'task': task['id'], 'model': 'fixture', 'repeat': 0,
               'response': {'choices': [{'message': message}]},
               'score': {'functional_pass': True}}
        protocols = ('bfcl-native-tool-calls-ast-v2', 'bfcl-native-tool-calls-ast-v3')
        for manifest, score in [(m, s) for version in protocols
                                for m, s in (({'protocol': version}, {}), ({}, {'protocol': version}))]:
            with self.subTest(manifest=manifest, score=score):
                run = self.run_regrade([dict(manifest, type='manifest'),
                                        dict(row, score=dict(row['score'], **score))])
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertIn('| fixture | bfcl_simple_python_110 | 0 | fail | pass |', run.stdout)

    def test_regrade_counts_duplicates_across_resumes_and_distinguishes_sampling_seeds(self):
        task = next(t for t in bfcl.load() if t['id'] == 'bfcl_simple_python_110')
        row = {'type': 'result', 'task': task['id'], 'model': 'fixture', 'repeat': 0,
               'response': {'choices': [{'message': reference_message(task)}]},
               'score': {'functional_pass': True}}
        seeded = dict(row, sampling_seed=42)
        # A legacy row without sampling_seed was sampled with the run seed (42 here),
        # so it is the same attempt as an explicit sampling_seed=42 row.
        run = self.run_regrade(
            [row, seeded, dict(row, repeat=1, error='runner stopped')],
            [dict(row, score={'functional_pass': False}), seeded,
             dict(row, sampling_seed=43), dict(row, repeat=1)],
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn('| fixture | 3 | 3 | 0 | 0 | 0 | 0 | 1 | 3 | 0 |', run.stdout)
        # The manifest `seed` selects tasks; legacy requests were sampled with the profile seed.
        run = self.run_regrade([{'type': 'manifest', 'seed': 7}, row], [seeded])
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn('| fixture | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |', run.stdout)
        run = self.run_regrade([{'type': 'manifest', 'seed': 42, 'profile': {'seed': 7}}, row], [seeded])
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn('| fixture | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |', run.stdout)

    def test_regrade_counts_checker_exceptions(self):
        task = next(t for t in bfcl.load() if t['id'] == 'bfcl_simple_python_110')
        row = {'type': 'result', 'task': task['id'], 'model': 'fixture', 'repeat': 0,
               'response': {'choices': [{'message': reference_message(task)}]},
               'score': {'adapted_pass': True, 'status': 'unknown',
                         'official_ast_error': {'type': 'checker_exception'}}}
        run = self.run_regrade([row])
        self.assertEqual(run.returncode, 0, run.stderr)
        # A recorded checker exception does not block re-grading once the port is fixed.
        self.assertIn('| fixture | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |', run.stdout)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'trace.jsonl'
            path.write_text(json.dumps(dict(row, score={'functional_pass': True})), encoding='utf-8')
            with patch('bench.bfcl.ast_checker', side_effect=TypeError('checker failed')):
                report = bfcl_regrade.disagreement_report([path])
        self.assertIn('| fixture | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |', report)
