"""Pinned BFCL sample and grading for native tool-call messages."""
import copy
import hashlib
import json
import math
import pathlib
import re

from .bfcl_ast import MissingArrayItems, ast_checker
from .status import Status

ROOT = pathlib.Path(__file__).resolve().parent.parent / 'data' / 'bfcl'
CATEGORIES = ('simple_python', 'multiple', 'parallel', 'parallel_multiple', 'irrelevance')
PROTOCOL = 'bfcl-native-tool-calls-ast-v3'
AST_PROTOCOLS = frozenset({'bfcl-native-tool-calls-ast-v2', PROTOCOL})
SUBSET_SHA256 = 'df5a3df5b38a20b42ba28a313c30894fbfa5153abc13953b41ab7c67c675d14c'


def schema(value):
    """Convert BFCL's Python type names to JSON Schema without mutating input."""
    if isinstance(value, list):
        return [schema(item) for item in value]
    if not isinstance(value, dict):
        return value
    result = {key: schema(item) for key, item in value.items()}
    if isinstance(result.get('type'), str):
        result['type'] = {'dict': 'object', 'float': 'number', 'list': 'array', 'tuple': 'array'}.get(result['type'], result['type'])
    return result


def load():
    raw = (ROOT / 'subset.jsonl').read_bytes()
    if hashlib.sha256(raw).hexdigest() != SUBSET_SHA256:
        raise ValueError('BFCL subset hash mismatch')
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != 100 or len({r['question']['id'] for r in rows}) != 100:
        raise ValueError('BFCL subset must contain 100 unique tasks')
    tasks = []
    for row in rows:
        question = row['question']
        if len(question['question']) != 1:
            raise ValueError('Only single-turn BFCL tasks are supported')
        mapping = {}
        tools = []
        for function in question['function']:
            name = re.sub(r'[^a-zA-Z0-9_-]', '_', function['name'])
            if name in mapping or not 1 <= len(name) <= 64:
                raise ValueError('Invalid or colliding normalized BFCL function name')
            mapping[name] = function['name']
            converted = schema(function)
            converted['name'] = name
            tools.append({'type': 'function', 'function': converted})
        tasks.append({'id': 'bfcl_' + question['id'], 'kind': 'bfcl',
                      'protocol': PROTOCOL,
                      'system': 'You are completing a hypothetical function-calling benchmark. All functions describe synthetic tools; calls are scored as data and never executed. Select the appropriate function calls and arguments for the request. If no available function can fulfill the request, do not call any function. Do not invent unavailable functions.',
                      'category': row['category'], 'messages': copy.deepcopy(question['question'][0]),
                      'tools': tools, 'name_mapping': mapping, 'source': row})
    return tasks


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON key')
        result[key] = value
    return result


def _equal(actual, expected):
    # JSON structural equality with booleans kept distinct from numbers.
    if isinstance(actual, bool) or isinstance(expected, bool):
        return type(actual) is type(expected) and actual == expected
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        return math.isfinite(actual) and math.isfinite(expected) and actual == expected
    if type(actual) is not type(expected):
        return False
    if isinstance(actual, dict):
        return actual.keys() == expected.keys() and all(_equal(actual[k], expected[k]) for k in actual)
    if isinstance(actual, list):
        return len(actual) == len(expected) and all(_equal(a, b) for a, b in zip(actual, expected))
    return actual == expected


def _matches(call, expected):
    if not isinstance(expected, dict) or len(expected) != 1:
        return False
    name, params = next(iter(expected.items()))
    if call[0] != name or not isinstance(params, dict) or set(call[1]) - set(params):
        return False
    for key, alternatives in params.items():
        if not isinstance(alternatives, list):
            return False
        if key not in call[1]:
            if '' not in alternatives:
                return False
        elif not any(_equal(call[1][key], allowed) for allowed in alternatives):
            return False
    return True


def _all_match(calls, expected):
    """Bipartite matching avoids greedy mistakes when alternatives overlap."""
    if len(calls) != len(expected):
        return False
    edges = [[i for i, answer in enumerate(expected) if _matches(call, answer)] for call in calls]
    owners = {}
    def visit(call_index, seen):
        for answer in edges[call_index]:
            if answer in seen:
                continue
            seen.add(answer)
            if answer not in owners or visit(owners[answer], seen):
                owners[answer] = call_index
                return True
        return False
    return all(visit(i, set()) for i in range(len(calls)))


UNDECODABLE_NOTE = 'undecodable_arguments_counted_as_no_call'
NON_OBJECT_NOTE = 'non_object_arguments_counted_as_no_call'


def _native_calls(raw_calls):
    for call in raw_calls:
        if call.get('type') != 'function':
            raise ValueError('Expected a native function call')
        function = call['function']
        name = function['name']
        arguments = function['arguments']
        if not isinstance(name, str) or not isinstance(arguments, str) or len(arguments) > 1024 * 1024:
            raise ValueError('Invalid native function name or arguments')
        yield name, arguments


def _irrelevance_no_call(result, native_calls):
    """Return a pass when the upstream decoder yields no usable call list."""
    passed = dict(result, status=Status.PASS, functional_pass=True,
                  official_ast_pass=True, official_ast_error=None)
    try:
        parameters = [json.loads(arguments) for _, arguments in native_calls]
    except (ValueError, RecursionError):
        return dict(passed, official_ast_note=UNDECODABLE_NOTE)
    if any(not isinstance(value, dict) for value in parameters):
        return dict(passed, official_ast_note=NON_OBJECT_NOTE)
    return None


def grade(task, message):
    """Never evaluate response text, invoke a function, or access external services."""
    result = {'functional_pass': False, 'strict_pass': False, 'status': Status.FORMAT_ERROR,
              'protocol': PROTOCOL, 'adapted_pass': False, 'official_ast_pass': False,
              'official_ast_error': {'type': 'format_error', 'details': ['Invalid native tool-call message.']}}
    try:
        if message.get('function_call') is not None:
            return result
        raw_calls = message.get('tool_calls')
        if raw_calls is None:
            raw_calls = []
        if not isinstance(raw_calls, list) or len(raw_calls) > 100:
            return result
        native_calls = _native_calls(raw_calls)
        if task.get('category') == 'irrelevance' and raw_calls:
            native_calls = list(native_calls)
            no_call = _irrelevance_no_call(result, native_calls)
            if no_call is not None:
                return no_call
        calls = []
        for name, arguments in native_calls:
            args = json.loads(arguments, object_pairs_hook=_unique_object,
                              parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
            if not isinstance(args, dict):
                return result
            mapping = task.get('name_mapping')
            original_name = (mapping or {}).get(name, name)
            if mapping is not None and name not in mapping:
                if task.get('category') not in ('multiple', 'parallel', 'parallel_multiple'):
                    return dict(result, status=Status.WRONG_ANSWER, official_ast_error={
                        'type': 'simple_function_checker:wrong_func_name',
                        'details': ['Function name is absent from the advertised tools.'],
                    })
                # An unadvertised name can coincide with an original name that needed normalization.
                original_name = None
            calls.append((original_name, args))
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError, OverflowError):
        return result

    # Missing task data is a harness problem (infra_error, which stops the run).
    try:
        source = task['source']
        answers = source['ground_truth']
        category = task.get('category', 'simple_python')
        descriptions = [] if category == 'irrelevance' else source['question']['function']
    except (TypeError, KeyError):
        return dict(result, status=Status.INFRA_ERROR, status_reason='task_data_error', official_ast_error={
            'type': 'task_data_error', 'details': ['BFCL task is missing its reference or function schema.'],
        })
    try:
        result['adapted_pass'] = _all_match(calls, answers)
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError, OverflowError) as exc:
        # Keep the AST verdict independent of the legacy grader, but leave a marker:
        # before WOR-294 this exception made the attempt an infra_error.
        result['adapted_error'] = type(exc).__name__
    # The checker walks model-controlled values. An exception there must not
    # stop a long unattended run, but it may also be a port bug, so it is
    # recorded as `unknown` (visible in every status count, still in the
    # pass@1 denominator) with an auditable reason rather than infra_error.
    try:
        checked = ast_checker(descriptions, [{name: args} for name, args in calls], answers, category)
    except MissingArrayItems as exc:
        return dict(result, status=Status.INFRA_ERROR, status_reason='missing_array_items', official_ast_error={
            'type': 'task_data_error:missing_array_items', 'details': [str(exc)],
        })
    except (RecursionError, OverflowError):
        return dict(result, status=Status.WRONG_ANSWER, official_ast_error={
            'type': 'argument_range', 'details': ['Argument nesting or numeric value exceeds checker limits.'],
        })
    except (ValueError, TypeError, KeyError, AttributeError, IndexError, StopIteration) as exc:
        return dict(result, status=Status.UNKNOWN, official_ast_error={
            'type': 'checker_exception', 'details': [type(exc).__name__ + ': ' + str(exc)[:200]],
        })

    passed = checked['valid']
    content = message.get('content')
    strict = (message.get('role') == 'assistant'
              and (content is None or isinstance(content, str))
              and (bool(calls) or isinstance(content, str) and bool(content.strip())))
    result.update(official_ast_pass=passed, functional_pass=passed, strict_pass=passed and strict,
                  official_ast_error=None if passed else {'type': checked['error_type'], 'details': checked['error']},
                  status=Status.PASS if passed else Status.WRONG_ANSWER)
    return result
