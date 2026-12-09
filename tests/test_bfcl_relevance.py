"""Compare native irrelevance grading with the pinned upstream runner."""

import hashlib
import inspect
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from bench import bfcl
from tests import upstream_bfcl_relevance as upstream


SNIPPETS = (
    (upstream._evaluate_single_relevance_entry, 'eval_checker/eval_runner.py',
     '8e0d70982159f2fb766c2adadbc6cfe2a80b4fa674eff07bc58cb02089a34078'),
    (upstream.is_function_calling_format_output, 'utils.py',
     '2b7f593788a15ec484782e157af2f187f933d241db33bbe9113434a04cc656ec'),
    (upstream.is_empty_output, 'utils.py',
     '35a1a1b03da326426aeceee2fcccced3a06fb9bd6436c63d54e35c77fb112c08'),
    (upstream.NativeHandler.decode_ast, 'model_handler/api_inference/openai_completion.py',
     'f84ef614f1fae9d1830f26d066aab89c23d431552f6321068b3b72744f4cd811'),
)

SOURCE_SHA256 = json.loads((bfcl.ROOT / 'PROVENANCE.json').read_text(encoding='utf-8'))[
    'relevance_checker']['source_sha256']

TASK = {'category': 'irrelevance', 'name_mapping': {'f': 'f'},
        'source': {'ground_truth': []}}


def snippet_bytes(function):
    lines, start = inspect.getsourcelines(function)
    source = Path(inspect.getfile(function)).read_bytes().splitlines(keepends=True)
    return b''.join(source[start - 1:start - 1 + len(lines)])


def call(arguments='{}', name='f'):
    return {'type': 'function', 'function': {'name': name, 'arguments': arguments}}


def message(*calls):
    return {'role': 'assistant', 'tool_calls': list(calls)}


def upstream_verdict(native_message, category='irrelevance'):
    class Handler(upstream.NativeHandler):
        def decode_ast(self, result, language, has_tool_call_tag):
            calls = result.get('tool_calls')
            if calls is None:
                calls = []
            decoded_input = [
                {entry['function']['name']: entry['function']['arguments']} for entry in calls
            ]
            return super().decode_ast(decoded_input, language, has_tool_call_tag)

    return upstream._evaluate_single_relevance_entry(
        Handler(), 'fixture', native_message, {}, 'fixture', category
    )['valid']


class RelevanceParityTests(unittest.TestCase):
    def test_vendored_snippets_match_pinned_source_hashes(self):
        for function, _, digest in SNIPPETS:
            with self.subTest(snippet=function.__name__):
                self.assertEqual(hashlib.sha256(snippet_bytes(function)).hexdigest(), digest)

    def assert_pinned_source_contains_snippet(self, function, relative_path, path):
        source = path.read_bytes()
        self.assertEqual(hashlib.sha256(source).hexdigest(), SOURCE_SHA256[relative_path], str(path))
        self.assertIn(snippet_bytes(function), source)

    def test_source_hash_rejects_changed_file_with_intact_snippet(self):
        function, relative_path, _ = SNIPPETS[0]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'altered.py'
            path.write_bytes(snippet_bytes(function) + b'\n# changed surrounding file\n')
            with self.assertRaises(AssertionError):
                self.assert_pinned_source_contains_snippet(function, relative_path, path)

    def test_source_comparison_has_no_implicit_checkout(self):
        with patch.dict(os.environ, {}, clear=True), self.assertRaises(unittest.SkipTest):
            self.upstream_roots()

    def upstream_roots(self):
        roots = []
        if extra := os.environ.get('BFCL_UPSTREAM_EXTRA_DIR'):
            roots.append((Path(extra), True))
        if checker := os.environ.get('BFCL_UPSTREAM_CHECKER'):
            roots.append((Path(checker).parents[2], False))
        if not roots:
            self.skipTest('Set BFCL_UPSTREAM_EXTRA_DIR or BFCL_UPSTREAM_CHECKER for source comparison')
        return roots

    def test_vendored_snippets_are_exact_substrings_of_available_upstream_files(self):
        roots = self.upstream_roots()
        for function, relative_path, _ in SNIPPETS:
            with self.subTest(snippet=function.__name__):
                paths = [root / (Path(relative_path).name if flat else relative_path)
                         for root, flat in roots]
                available = [path for path in paths if path.is_file()]
                if not available:
                    self.skipTest(f'Pinned {relative_path} is unavailable')
                for path in available:
                    self.assert_pinned_source_contains_snippet(function, relative_path, path)

    def test_native_irrelevance_parity(self):
        cases = {
            'absent': {}, 'text': {'content': 'No tool applies.'},
            'blank text': {'content': ' '}, 'null tool_calls': {'tool_calls': None},
            'empty tool_calls': message(), 'null legacy field': {'function_call': None},
            'unknown name': message(call(name='unknown')),
            'empty name': message(call(name='')),
            'multiple valid': message(call(), call('{"x":1}')),
            'valid then undecodable': message(call(), call('bad')),
            'undecodable then valid': message(call('bad'), call()),
            'unknown then undecodable': message(call(name='unknown'), call('bad')),
            'valid then non-object': message(call(), call('null')),
            'non-object then valid': message(call('[]'), call()),
            'duplicate then non-object': message(call('{"x":1,"x":2}'), call('1')),
            'non-object then NaN object': message(call('false'), call('{"x":NaN}')),
            'two non-objects': message(call('false'), call('[]')),
            'depth failure': message(call('[' * 10000 + ']' * 10000)),
            'integer digit limit': message(call('{"x":' + '9' * 5000 + '}')),
            'call limit boundary': message(*[call()] * 100),
            'length boundary': message(call('{}' + ' ' * (1024 * 1024 - 2))),
        }
        for arguments in (
            '{}', '{"x":1}', '', ' \n\t', '{', 'bad', '{} trailing', '{}{}',
            '{"x":}', "{'x':1}", '{"x":1,}', 'null', '0', '-3', '1.25', 'true',
            'false', '"text"', '[]', '[{}]', '[1]', 'NaN', 'Infinity', '-Infinity',
            '{"x":NaN}', '{"x":Infinity}', '{"x":-Infinity}', '{"x":1,"x":2}',
            '{"x":{"a":1,"a":2}}', '{"x":[null,{},[]]}', ' \n{}\t',
        ):
            cases[f'arguments {arguments!r}'] = message(call(arguments))
        for label, native_message in cases.items():
            with self.subTest(shape=label):
                self.assertEqual(bfcl.grade(TASK, native_message)['official_ast_pass'],
                                 upstream_verdict(native_message))

    def test_documented_native_envelope_divergences(self):
        cases = {
            'legacy function_call is unsupported': {'function_call': {'name': 'f', 'arguments': '{}'}},
            'non-list tool_calls': {'tool_calls': 'bad'},
            'empty non-list tool_calls': {'tool_calls': {}},
            'call must be an object': message(None),
            'function must be present': message({'type': 'function'}),
            'function must be an object': message({'type': 'function', 'function': []}),
            'name must be present': message({'type': 'function', 'function': {'arguments': '{}'}}),
            'name must be a string': message(call('bad', name=7)),
            'type must be function': message(dict(call('bad'), type='other')),
            'type must be present': message({'function': call('bad')['function']}),
            'arguments must be present': message({'type': 'function', 'function': {'name': 'f'}}),
            'arguments must be a string': message(call(None)),
            'object arguments must be encoded': message(call({})),
            'byte arguments must be strings': message(call(b'null')),
            'bad JSON cannot mask an invalid envelope': message(call('bad'), call(5)),
            'oversized arguments': message(call(' ' * (1024 * 1024 + 1))),
            'oversized arguments cannot be masked': message(call('bad'), call(' ' * (1024 * 1024 + 1))),
            'too many calls': message(*[call('bad')] * 101),
        }
        for reason, native_message in cases.items():
            with self.subTest(reason=reason):
                self.assertTrue(upstream_verdict(native_message))
                score = bfcl.grade(TASK, native_message)
                self.assertFalse(score['official_ast_pass'])
                self.assertEqual(score['status'], 'format_error')

    def test_upstream_relevance_is_complementary(self):
        for native_message, has_call in (
            (message(call()), True), (message(call(name='unknown')), True),
            (message(), False), (message(call('bad')), False),
            (message(call(), call('null')), False),
        ):
            with self.subTest(message=native_message):
                self.assertEqual(upstream_verdict(native_message, 'relevance'), has_call)
                self.assertEqual(upstream_verdict(native_message), not has_call)

    def test_no_call_notes_distinguish_decode_failure_from_non_object_json(self):
        malformed = bfcl.grade(TASK, message(call('bad')))
        non_object = bfcl.grade(TASK, message(call('null')))
        for score in (malformed, non_object):
            self.assertTrue(score['functional_pass'])
            self.assertFalse(score['strict_pass'])
            self.assertFalse(score['adapted_pass'])
            self.assertEqual(score['status'], 'pass')
        self.assertEqual(malformed['official_ast_note'], 'undecodable_arguments_counted_as_no_call')
        self.assertEqual(non_object['official_ast_note'], 'non_object_arguments_counted_as_no_call')
        self.assertEqual(bfcl.grade(TASK, message(call('null'), call('bad')))['official_ast_note'],
                         'undecodable_arguments_counted_as_no_call')
        for plain in (message(), message(call())):
            self.assertNotIn('official_ast_note', bfcl.grade(TASK, plain))
