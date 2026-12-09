# SPDX-License-Identifier: Apache-2.0
# Upstream: https://github.com/ShishirPatil/gorilla
# Revision: 6ea57973c7a6097fd7c5915698c54c17c5b1b6c8
# Path: berkeley-function-call-leaderboard/bfcl_eval/eval_checker/ast_eval/ast_checker.py
# Upstream file SHA256: 2aae7a68461a8f76c0be3894c8901b66b56967a1989d3ab066051e3fb97f1538
# Source pin recorded in data/bfcl/PROVENANCE.json.
# Adapted Python-only port for decoded single-turn calls with original names.
# Omits Java/JavaScript conversion and model-specific name handling. Adds a
# no-call irrelevance branch and a guard for malformed dictionary items, and
# rewrites diagnostics, limiting failures to one error entry. Lookup of a
# missing function description raises StopIteration instead of returning None.
# See data/bfcl/LICENSE for the upstream Apache-2.0 license.
"""Score decoded single-turn Python calls using BFCL's AST rules."""

import re


PYTHON_TYPE_MAPPING = {
    'string': str,
    'integer': int,
    'float': float,
    'boolean': bool,
    'array': list,
    'tuple': list,
    'dict': dict,
    'any': str,
}


def _failure(error_type, detail):
    return {'valid': False, 'error_type': error_type, 'error': [detail]}


class MissingArrayItems(ValueError):
    pass


def missing_array_items(schema):
    for param, property_schema in schema['properties'].items():
        if property_schema['type'] in ('array', 'tuple') and not _has_array_item_type(property_schema):
            yield ('properties', param)


def _has_array_item_type(property_schema):
    items = property_schema.get('items')
    return isinstance(items, dict) and 'type' in items


def ast_checker(func_descriptions, calls, possible_answers, category):
    """Check lists of one-key call dictionaries in their original BFCL names."""
    if category == 'irrelevance':
        if calls:
            return _failure('irrelevance:unexpected_call', 'Expected no function calls.')
        return {'valid': True}
    if 'parallel' in category:
        return parallel_function_checker_no_order(func_descriptions, calls, possible_answers)
    if 'multiple' in category:
        return multiple_function_checker(func_descriptions, calls, possible_answers)
    if len(calls) != 1:
        return _failure('simple_function_checker:wrong_count', 'Expected one function call.')
    return simple_function_checker(func_descriptions[0], calls[0], possible_answers[0])


def _description(func_descriptions, answer):
    name = next(iter(answer))
    return next(description for description in func_descriptions if description['name'] == name)


def multiple_function_checker(func_descriptions, calls, possible_answers):
    if len(calls) != len(possible_answers):
        return _failure('multiple_function_checker:wrong_count', 'Wrong number of function calls.')
    answer = possible_answers[0]
    return simple_function_checker(_description(func_descriptions, answer), calls[0], answer)


def parallel_function_checker_no_order(func_descriptions, calls, possible_answers):
    if len(calls) != len(possible_answers):
        return _failure('parallel_function_checker_no_order:wrong_count', 'Wrong number of function calls.')

    # BFCL greedily takes the first unmatched call for each expected answer.
    matched = set()
    for answer_index, answer in enumerate(possible_answers):
        description = _description(func_descriptions, answer)
        failure = None
        for index, call in enumerate(calls):
            if index in matched:
                continue
            result = simple_function_checker(description, call, answer)
            if result['valid']:
                matched.add(index)
                break
            if failure is None or description['name'] in call:
                failure = f"Call {index}: {result['error'][0]}"
        else:
            return _failure('parallel_function_checker_no_order:cannot_find_match',
                            f'No matching call for expected call {answer_index}. {failure}')
    return {'valid': True}


def _type_check(param, value, alternatives, expected_type, nested_type=None):
    # A reference may use a variable in place of a value of the declared type.
    alternative_type = next((type(answer) for answer in alternatives if answer != ''), None)
    is_variable = alternative_type is not None and alternative_type is not expected_type

    if type(value) is expected_type:
        # Upstream checks one level of array or tuple items. The omission marker
        # (or another non-list alternative) imposes no nested type constraint.
        if nested_type is None or any(
            type(answer) is not list or all(
                _type_check(param, item, answer, nested_type)['valid'] for item in value
            ) for answer in alternatives
        ):
            return {'valid': True, 'is_variable': is_variable}
        return _failure('type_error:nested', f'Incorrect item type for parameter {param!r}. '
                        f'Expected {nested_type.__name__} items.')

    if type(value) is alternative_type:
        return {'valid': True, 'is_variable': True}
    return _failure('type_error:simple', f'Incorrect type for parameter {param!r}. '
                    f'Expected {expected_type.__name__}, got {type(value).__name__}.')


def _standardize(value):
    if type(value) is str:
        return re.sub(r"[ ,./\-_*^]", '', value).lower().replace("'", '"')
    return value


def _dict_checker(output, alternatives):
    # An omission alternative can let malformed items past the upstream type check.
    if type(output) is not dict:
        return _failure('type_error:nested', 'Expected a dictionary item.')
    result = _failure('dict_checker:unclear', 'No matching dictionary alternative.')
    for answer in alternatives:
        if answer == '':
            continue
        for key, value in output.items():
            if key not in answer:
                result = _failure('value_error:dict_key', f'Unexpected dictionary key {key!r}.')
                break
            if _standardize(value) not in [_standardize(item) for item in answer[key]]:
                result = _failure('value_error:dict_value', f'Invalid value for dictionary key {key!r}.')
                break
        else:
            missing = next((key for key in answer if key not in output and '' not in answer[key]), None)
            if missing is None:
                return {'valid': True}
            result = _failure('value_error:dict_key', f'Missing dictionary key {missing!r}.')
    return result


def _list_dict_checker(output, alternatives):
    result = _failure('list_dict_checker:unclear', 'No matching list of dictionaries.')
    for answer in alternatives:
        if len(output) != len(answer):
            result = _failure('value_error:list_dict_count', 'Wrong number of dictionaries in the list.')
            continue
        for item, expected in zip(output, answer):
            result = _dict_checker(item, [expected])
            if not result['valid']:
                break
        else:
            return {'valid': True}
    return result


def _value_check(param, value, alternatives, expected_type, nested_type, is_variable):
    if is_variable:
        matches = value in alternatives
        error_type = 'value_error:others'
    elif expected_type is dict:
        return _dict_checker(value, alternatives)
    elif expected_type is list and nested_type is dict:
        return _list_dict_checker(value, alternatives)
    elif expected_type is str:
        matches = _standardize(value) in [_standardize(a) for a in alternatives if type(a) is str]
        error_type = 'value_error:string'
    elif expected_type is list:
        matches = [_standardize(item) for item in value] in [
            [_standardize(item) for item in answer] for answer in alternatives
        ]
        error_type = 'value_error:list/tuple'
    else:
        matches = value in alternatives
        error_type = 'value_error:others'

    if not matches:
        return _failure(error_type, f'Invalid value for parameter {param!r}.')
    return {'valid': True}


def simple_function_checker(description, call, possible_answer):
    name = description['name']
    properties = description['parameters']['properties']
    required = description['parameters']['required']
    expected = next(iter(possible_answer.values()))
    if name not in call:
        return _failure('simple_function_checker:wrong_func_name', f'Expected function {name!r}.')

    params = call[name]
    for param in required:
        if param not in params:
            return _failure('simple_function_checker:missing_required', f'Missing required parameter {param!r}.')

    for param, value in params.items():
        if param not in properties or param not in expected:
            return _failure('simple_function_checker:unexpected_param', f'Unexpected parameter {param!r}.')

        property_schema = properties[param]
        schema_type = property_schema['type']
        expected_type = PYTHON_TYPE_MAPPING[schema_type]
        nested_type = None
        if schema_type in ('array', 'tuple'):
            if not _has_array_item_type(property_schema):
                path = ('properties', param, 'items', 'type')
                raise MissingArrayItems(f"Function {name!r} has no array item type at {path!r}.")
            nested_type = PYTHON_TYPE_MAPPING[property_schema['items']['type']]
        if schema_type == 'tuple' and type(value) is tuple:
            value = list(value)
        if schema_type == 'float' and type(value) is int:
            value = float(value)

        checked = _type_check(param, value, expected[param], expected_type, nested_type)
        if not checked['valid']:
            return checked
        checked = _value_check(param, value, expected[param], expected_type, nested_type, checked['is_variable'])
        if not checked['valid']:
            return checked

    for param, alternatives in expected.items():
        if param not in params and '' not in alternatives:
            return _failure('simple_function_checker:missing_optional',
                            f'Parameter {param!r} is required by the reference answer.')
    return {'valid': True}
