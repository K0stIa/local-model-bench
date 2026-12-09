"""Offline tests for the two HumanEval+ execution phases."""
import base64
import builtins
import contextlib
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import io
import math
import os
import signal
import subprocess
from pathlib import Path
import struct
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from bench import humanevalplus, reference_values, sandbox
from bench.verify_references import verify_humanevalplus


def task(canonical='    return x + 1\n'):
    return {
        'id': 'HumanEval/fixture',
        'source': {
            'entry_point': 'solve',
            'atol': 0,
            'base_input': [[1]],
            'plus_input': [[2]],
            'prompt': 'def solve(x):\n',
            'canonical_solution': canonical,
        },
    }


def run_fixture(source, *, cpu_seconds, capture_reference=False, reference_ready=None, files=None,
                **limits):
    """Execute trusted fixture code with a fresh namespace and simulated CPU clock."""
    used = 0

    def spend(amount):
        nonlocal used
        used += amount
        if used > cpu_seconds:
            raise TimeoutError('simulated CPU limit')

    stdout = io.StringIO()
    stderr = io.StringIO()
    numpy = SimpleNamespace(
        ndarray=type('ndarray', (), {}), generic=type('generic', (), {}),
        allclose=lambda actual, expected, rtol, atol: math.isclose(
            actual, expected, rel_tol=rtol, abs_tol=atol,
        ),
    )
    status = 'pass'
    folder = tempfile.TemporaryDirectory()
    for name, data in (files or {}).items():
        (Path(folder.name) / name).write_bytes(data)
    source = source.replace("'/work/", f"'{folder.name}/")
    with (patch.dict(sys.modules, numpy=numpy), patch.object(builtins, 'spend', spend, create=True),
          contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr)):
        try:
            exec(compile(source, 'fixture sandbox', 'exec'), {})
        except AssertionError:
            status = 'wrong_answer'
        except TimeoutError:
            status = 'timeout_cpu'
        except Exception as error:
            status = 'runtime_error'
            stderr.write(f'{type(error).__name__}: {error}\n')
    folder.cleanup()
    result = {'status': status, 'passed': status == 'pass', 'stderr': stderr.getvalue(),
              'stdout': stdout.getvalue()}
    if capture_reference:
        result['captured_stdout'] = stdout.getvalue().encode()
    if reference_ready is not None:
        result['reference_ready'] = reference_ready in stdout.getvalue().splitlines()
    return result


def reference_calls(execute):
    return [call for call in execute.call_args_list
            if call.kwargs.get('capture_reference') and 'reference_ready' not in call.kwargs]


class ReferenceCacheTests(unittest.TestCase):
    def setUp(self):
        versions = patch.object(humanevalplus, '_sandbox_versions', return_value=('3.12.0', '2.0.0'))
        versions.start()
        self.addCleanup(versions.stop)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.cache = Path(directory.name)
        environment = patch.dict(os.environ, {'BENCH_HUMANEVALPLUS_CACHE_DIR': str(self.cache)})
        environment.start()
        self.addCleanup(environment.stop)

    def test_builtin_subclasses_pass_real_encoder_and_fixture_judge(self):
        cases = [
            ('Counter(a=x)', "{'a': x}"),
            ("defaultdict(int, a=x)", "{'a': x}"),
            ('OrderedDict(a=x)', "{'a': x}"),
            ("namedtuple('Pair', 'first second')(x, x)", '(x, x)'),
        ]
        cases.extend((f'Sub({value})', value) for value in (
            'str(x)', 'int(x)', 'float(x)', '[x]', '{x: x}', '(x,)',
            '{x}', 'frozenset([x])', 'bytes([x])',
        ))
        bases = ['str', 'int', 'float', 'list', 'dict', 'tuple', 'set', 'frozenset', 'bytes']
        for index, (actual, expected) in enumerate(cases):
            with self.subTest(actual=actual):
                setup = 'from collections import Counter, defaultdict, OrderedDict, namedtuple\n'
                if index >= 4:
                    setup += f'''class Sub({bases[index - 4]}):
    def explode(self, *args):
        raise AssertionError('subclass override invoked')
    __iter__ = __eq__ = __str__ = __int__ = __float__ = items = hex = explode
'''
                source = setup + f'def solve(x): return [{{"nested": {actual}}}, True]'
                fixture = task(f'    return [{{"nested": {expected}}}, True]\n')
                fixture['id'] = f'HumanEval/subclass-{index}'
                with patch.object(humanevalplus, 'execute', side_effect=run_fixture):
                    score = humanevalplus.grade(fixture, {'content': source})
                self.assertEqual(score['status'], 'pass', score)

    def test_normalization_failure_yields_unsupported_and_wrong_answer(self):
        source = 'def solve(x):\n    out = []\n    out.append(out)\n    return out'
        with patch.object(humanevalplus, 'execute', side_effect=run_fixture):
            score = humanevalplus.grade(task(), {'content': source})
        self.assertEqual(score['status'], 'wrong_answer')

    def test_grade_tightens_owned_cache_once_and_preserves_group_read(self):
        answer = {'content': 'def solve(x): return x + 1'}
        self.cache.chmod(0o775)
        with (patch.object(humanevalplus, 'execute', side_effect=run_fixture),
              contextlib.redirect_stderr(io.StringIO()) as warning):
            for _ in range(2):
                self.assertEqual(humanevalplus.grade(task(), answer)['status'], 'pass')
        self.assertEqual(self.cache.stat().st_mode & 0o777, 0o755)
        self.assertEqual(warning.getvalue().splitlines(), [
            f'warning: tightened cache directory {self.cache} from 0775 to 0755',
        ])

    def test_grade_rejects_nonowner_cache_before_reference_work(self):
        owner = self.cache.stat().st_uid
        for mode in (0o755, 0o775, 0o777):
            with self.subTest(mode=mode):
                self.cache.chmod(mode)
                with (patch.object(os, 'getuid', return_value=owner + 1),
                      patch.object(humanevalplus, 'execute') as execute):
                    score = humanevalplus.grade(task(), {'content': 'def solve(x): return x + 1'})
                execute.assert_not_called()
                self.assertEqual(score['status'], 'infra_error')
                self.assertEqual(score['execution']['status_reason'], 'reference_not_ready')
                self.assertIn('not owned by the current user', score['execution']['stderr'])
                self.assertEqual(self.cache.stat().st_mode & 0o777, mode)

    def test_reference_failure_is_infrastructure_and_never_runs_candidate(self):
        failure = {'status': 'timeout_cpu', 'passed': False, 'stderr': ''}
        with patch.object(humanevalplus, 'execute', return_value=failure) as execute:
            score = humanevalplus.grade(task(), {'content': 'def solve(x): return 0'})
        self.assertEqual(score['status'], 'infra_error')
        self.assertEqual(score['execution']['status_reason'], 'reference_failed')
        self.assertFalse(score['functional_pass'])
        self.assertFalse(score['strict_pass'])
        self.assertEqual(score['input_cases'], 2)
        self.assertEqual(len(score['reference_cache_key']), 64)
        self.assertEqual(execute.call_count, 1)
        self.assertNotIn('def solve(x): return 0', execute.call_args.args[0])

    def test_cache_reproduces_key_and_bytes_and_is_reused_across_answers(self):
        fixture = task()
        with patch.object(humanevalplus, 'execute', side_effect=run_fixture) as execute:
            first = humanevalplus.grade(fixture, {'content': 'def solve(x): return x + 1'})
            key = first['reference_cache_key']
            entry = self.cache / f'{key}.ref'
            data = entry.read_bytes()
            digest = hashlib.sha256(data.partition(b'\n')[2]).hexdigest()
            self.assertEqual(first['reference_payload_sha256'], digest)
            wrong = humanevalplus.grade(fixture, {'content': 'def solve(x): return x'})
            self.assertEqual(wrong['reference_cache_key'], key)
            self.assertEqual(wrong['reference_payload_sha256'], digest)
            self.assertEqual(wrong['status'], 'wrong_answer')
            self.assertFalse(wrong['strict_pass'])
            self.assertEqual(execute.call_count, 5)  # reference, candidate, judge; candidate, judge
            entry.unlink()
            rebuilt = humanevalplus.grade(fixture, {'content': 'def solve(x): return x + 1'})
        self.assertTrue(first['functional_pass'])
        self.assertTrue(first['strict_pass'])
        self.assertEqual(rebuilt['reference_cache_key'], key)
        self.assertEqual(entry.read_bytes(), data)
        self.assertEqual(len(reference_calls(execute)), 2)

    def test_dataset_hash_exact_inputs_and_protocol_invalidate_cache(self):
        fixture = task()
        answer = {'content': 'def solve(x): return x + 1'}
        with patch.object(humanevalplus, 'execute', side_effect=run_fixture) as execute:
            initial = humanevalplus.grade(fixture, answer)
            with patch.object(humanevalplus, 'SHA256', 'a' * 64):
                dataset_updated = humanevalplus.grade(fixture, answer)
            with patch.object(humanevalplus, 'PROTOCOL', 'synthetic-future-protocol'):
                protocol_updated = humanevalplus.grade(fixture, answer)
            fixture['source']['plus_input'] = [[3]]
            inputs_updated = humanevalplus.grade(fixture, answer)
        scores = (initial, dataset_updated, protocol_updated, inputs_updated)
        self.assertEqual(len({score['reference_cache_key'] for score in scores}), 4)
        self.assertTrue(all(score['functional_pass'] for score in scores))
        self.assertEqual(len(reference_calls(execute)), 4)

    def test_generator_code_changes_invalidate_cache(self):
        fixture = task()
        answer = {'content': 'def solve(x): return x + 1'}
        with patch.object(humanevalplus, 'execute', side_effect=run_fixture):
            initial = humanevalplus.grade(fixture, answer)
            with patch.object(humanevalplus, 'VALUE_CODEC', humanevalplus.VALUE_CODEC + '\n# edited\n'):
                codec_changed = humanevalplus.grade(fixture, answer)
        self.assertNotEqual(initial['reference_cache_key'], codec_changed['reference_cache_key'])

    def test_unsupported_reference_value_types_are_reference_failures(self):
        fixture = task('    return complex(x)\n')
        with patch.object(humanevalplus, 'execute', side_effect=run_fixture):
            score = humanevalplus.grade(fixture, {'content': 'def solve(x): return complex(x)'})
        self.assertEqual(score['status'], 'infra_error')
        self.assertFalse(score['functional_pass'])

    def test_expected_values_reach_candidate_with_original_types(self):
        fixture = task('    return {"values": ([x, -0.0, float("inf")], 10 ** 5000)}\n')
        expected = 'def solve(x): return {"values": ([x, -0.0, float("inf")], 10 ** 5000)}'
        wrong_type = 'def solve(x): return {"values": [[x, -0.0, float("inf")], 10 ** 5000]}'
        with patch.object(humanevalplus, 'execute', side_effect=run_fixture):
            good = humanevalplus.grade(fixture, {'content': f'```python\n{expected}\n```'})
            wrong = humanevalplus.grade(fixture, {'content': wrong_type})
        self.assertTrue(good['functional_pass'])
        self.assertFalse(good['strict_pass'])
        self.assertEqual(wrong['status'], 'wrong_answer')

    def test_cache_corruption_is_rebuilt_and_concurrent_models_share_one_generation(self):
        fixture = task()
        answer = {'content': 'def solve(x): return x + 1'}
        key = humanevalplus._cache_key(fixture['id'], reference_values.encode([[1], [2]]))
        (self.cache / f'{key}.ref').write_bytes(b'incomplete file')
        together = threading.Barrier(3)

        def grade():
            together.wait(timeout=5)
            return humanevalplus.grade(fixture, answer)

        with (patch.object(humanevalplus, '_generate_reference',
                           return_value=(gzip.compress(b'2\n3\n', mtime=0), None)) as generate,
              patch.object(humanevalplus, 'execute', return_value={'status': 'pass', 'passed': True}),
              ThreadPoolExecutor(max_workers=2) as pool):
            attempts = [pool.submit(grade) for _ in range(2)]
            together.wait(timeout=5)
            self.assertEqual([attempt.result(timeout=5)['reference_cache_key'] for attempt in attempts], [key, key])
        generate.assert_called_once()
        self.assertIsNotNone(humanevalplus._read_cache(self.cache / f'{key}.ref', key))

    def test_candidate_source_has_no_canonical_source_or_cache_path(self):
        fixture = task('    # canonical private marker\n    return x + 1\n')
        candidate = '''def solve(x):
    import inspect
    caller = inspect.currentframe().f_back
    assert 'reference' not in caller.f_globals
    return x + 1
'''
        with patch.object(humanevalplus, 'execute', side_effect=run_fixture) as execute:
            score = humanevalplus.grade(fixture, {'content': candidate})
        reference, candidate, judge = [call.args[0] for call in execute.call_args_list]
        self.assertIn('canonical private marker', reference)
        for source in (candidate, judge):
            self.assertNotIn('canonical private marker', source)
            self.assertNotIn(str(self.cache), source)
        self.assertTrue(score['functional_pass'])

    def test_missing_or_malformed_reference_payload_is_not_ready_and_can_retry(self):
        fixture = task()
        for captured in (b'no payload', b'REFERENCE_PAYLOAD invalid!', b'REFERENCE_PAYLOAD YQ=='):
            with self.subTest(captured=captured):
                with patch.object(humanevalplus, 'execute', return_value={
                    'status': 'pass', 'passed': True, 'captured_stdout': captured,
                }) as execute:
                    score = humanevalplus.grade(fixture, {'content': ''})
                self.assertEqual(score['status'], 'infra_error')
                self.assertEqual(score['execution']['status_reason'], 'reference_not_ready')
                self.assertEqual(execute.call_count, 1)
                self.assertEqual(list(self.cache.glob('*.ref')), [])
        with patch.object(humanevalplus, 'execute', side_effect=run_fixture):
            score = humanevalplus.grade(fixture, {'content': 'def solve(x): return x + 1'})
        self.assertTrue(score['functional_pass'])

    def test_slow_reference_and_candidate_get_separate_cpu_budgets(self):
        fixture = task('    spend(0.45)\n    return x + 1\n')
        answer = {'content': 'def solve(x):\n    spend(0.45)\n    return x + 1'}
        combined = run_fixture('spend(0.9)\nspend(0.9)', cpu_seconds=1)
        self.assertEqual(combined['status'], 'timeout_cpu')
        with (patch.dict(humanevalplus.LIMITS, cpu_seconds=1),
              patch.object(humanevalplus, 'execute', side_effect=run_fixture) as execute):
            score = humanevalplus.grade(fixture, answer)
        self.assertTrue(score['functional_pass'])
        self.assertEqual([call.kwargs['cpu_seconds'] for call in execute.call_args_list], [1, 1, 1])
        self.assertEqual([call.kwargs['timeout'] for call in execute.call_args_list], [90, 90, 90])
        self.assertEqual([call.kwargs['memory_mib'] for call in execute.call_args_list], [1024, 1024, 1024])

    def test_unwritable_cache_directory_is_reference_not_ready_and_runs_nothing(self):
        blocker = self.cache / 'a-file'
        blocker.write_text('x')
        with (patch.dict(os.environ, {'BENCH_HUMANEVALPLUS_CACHE_DIR': str(blocker / 'cache')}),
              patch.object(humanevalplus, 'execute', side_effect=run_fixture) as execute):
            score = humanevalplus.grade(task(), {'content': 'def solve(x): return x + 1'})
        self.assertEqual(score['status'], 'infra_error')
        self.assertEqual(score['execution']['status_reason'], 'reference_not_ready')
        self.assertFalse(score['functional_pass'])
        execute.assert_not_called()

    def test_cache_write_oserror_uses_generated_payload_for_current_grade(self):
        with (patch.object(humanevalplus, 'execute', side_effect=run_fixture) as execute,
              patch.object(humanevalplus, '_write_cache', side_effect=OSError('disk full'))):
            score = humanevalplus.grade(task(), {'content': 'def solve(x): return x + 1'})
        self.assertTrue(score['functional_pass'])
        expected = execute.call_args.kwargs['files']['expected.gz']
        self.assertEqual(score['reference_payload_sha256'], hashlib.sha256(expected).hexdigest())
        self.assertEqual(list(self.cache.glob('*.ref')), [])

    def test_reference_outputs_reports_cache_hit_only_after_successful_write(self):
        serialized_inputs = b'fixture inputs'
        key = 'fixture'
        payload = b'validated payload'
        with (patch.object(humanevalplus, '_generate_reference', return_value=(payload, None)) as generate,
              patch.object(humanevalplus, '_read_cache', side_effect=[None, None, None, None, payload]),
              patch.object(humanevalplus, '_write_cache', side_effect=[OSError('disk full'), None])):
            def outputs():
                return humanevalplus._reference_outputs({}, serialized_inputs, 1, key, self.cache)

            self.assertEqual(outputs(), (payload, None, False))
            self.assertEqual(outputs(), (payload, None, False))
            self.assertEqual(outputs(), (payload, None, True))
        self.assertEqual(generate.call_count, 2)

    def test_cache_hit_needs_no_writable_lock_but_cache_miss_does(self):
        answer = {'content': 'def solve(x): return x + 1'}
        with patch.object(humanevalplus, 'execute', side_effect=run_fixture) as execute:
            self.assertTrue(humanevalplus.grade(task(), answer)['functional_pass'])
            original_open = Path.open

            def read_only(path, mode='r', *args, **kwargs):
                if path.suffix == '.lock' and mode == 'a':
                    raise PermissionError('fixture read-only cache')
                return original_open(path, mode, *args, **kwargs)

            with patch.object(Path, 'open', read_only):
                hit = humanevalplus.grade(task(), answer)
                miss = humanevalplus.grade({**task(), 'id': 'HumanEval/other-fixture'}, answer)
        self.assertTrue(hit['functional_pass'])
        self.assertEqual(miss['status'], 'infra_error')
        self.assertEqual(miss['execution']['status_reason'], 'reference_not_ready')
        self.assertEqual(len(reference_calls(execute)), 1)

    def test_cache_write_failure_regenerates_reference_on_next_grade(self):
        answer = {'content': 'def solve(x): return x + 1'}
        with patch.object(humanevalplus, 'execute', side_effect=run_fixture) as execute:
            with patch.object(humanevalplus, '_write_cache', side_effect=OSError('disk full')):
                first = humanevalplus.grade(task(), answer)
            second = humanevalplus.grade(task(), answer)
            third = humanevalplus.grade(task(), answer)
        self.assertEqual(len(reference_calls(execute)), 2)
        for score in (first, second, third):
            self.assertTrue(score['functional_pass'])
            self.assertEqual(score['reference_payload_sha256'], first['reference_payload_sha256'])

    def test_differential_candidate_cpu_timeout_preserves_prior_mismatch(self):
        with patch.object(humanevalplus, 'execute', side_effect=run_fixture):
            for value, status in ((2, 'timeout_cpu'), (9, 'wrong_answer')):
                with self.subTest(value=value):
                    answer = {'content': f'def solve(x):\n    if x == 2: spend(1000)\n    return {value}'}
                    score = humanevalplus.grade(task(), answer)
                    self.assertEqual(score['status'], status)
                    self.assertFalse(score['functional_pass'])
                    if value == 9:
                        self.assertEqual(score['execution']['status_reason'], 'wrong_before_failure')

    def test_differential_length_finish_overrides_passing_grade_in_jsonl(self):
        import json
        from bench.__main__ import main

        output = self.cache / 'length.jsonl'
        response = {'choices': [{'finish_reason': 'length',
                                 'message': {'content': 'def solve(x): return x + 1'}}]}
        argv = ['bench', 'run', '--suite', 'humanevalplus', '--model', 'fixture',
                '--endpoint', 'http://127.0.0.1/v1', '--profile', 'profiles/native-default.json',
                '--output', str(output)]
        with (patch.object(sys, 'argv', argv), contextlib.redirect_stdout(io.StringIO()),
              patch('bench.__main__.load_suite', return_value=[{**task(), 'kind': 'humanevalplus',
                                                               'messages': []}]),
              patch('bench.__main__._preflight', return_value={}),
              patch('bench.__main__.ensure_idle', return_value=None),
              patch('bench.__main__.complete', return_value=response),
              patch.object(humanevalplus, 'execute', side_effect=run_fixture) as execute):
            main()
        _, result = map(json.loads, output.read_text().splitlines())
        self.assertEqual(execute.call_count, 3)
        score = result['score']
        self.assertTrue(score['execution']['passed'])
        self.assertEqual(score['status'], 'truncated')
        self.assertTrue(score['truncated'])
        self.assertFalse(score['functional_pass'])
        self.assertFalse(score['strict_pass'])

    def test_judge_rejects_unsupported_types_that_compare_equal(self):
        fixture = task('    return 1\n')
        for name, module in (('Decimal', 'decimal'), ('Fraction', 'fractions')):
            with self.subTest(name=name), patch.object(humanevalplus, 'execute', side_effect=run_fixture):
                source = f'from {module} import {name}\ndef solve(x): return {name}(1)'
                score = humanevalplus.grade(fixture, {'content': source})
                self.assertEqual(score['status'], 'wrong_answer')

    def test_judge_accepts_large_bool_int_encodings_that_compare_equal(self):
        fixture = task('    return [1] * 10000\n')
        with patch.object(humanevalplus, 'execute', side_effect=run_fixture):
            score = humanevalplus.grade(fixture, {'content': 'def solve(x): return [True] * 10000'})
        self.assertTrue(score['functional_pass'], score['execution'])

    def test_judge_caps_decompressed_candidate_line(self):
        want = b'2\n'
        bound = 8 * len(want) + 65536
        with patch.object(humanevalplus, 'execute', side_effect=run_fixture):
            for size, verdict in ((bound, 'pass'), (bound + 1, 'fail')):
                with self.subTest(size=size):
                    # JSON trailing whitespace preserves equality if the full line is read.
                    got = b'2' + b' ' * (size - 2) + b'\n'
                    result, _ = humanevalplus._judge(task()['source'], gzip.compress(want), gzip.compress(got))
                    self.assertEqual(result, verdict)

    def test_fake_launcher_preserves_differential_failure_precedence(self):
        expected = gzip.compress(b'2\n3\n')
        for status in ('timeout_cpu', 'timeout_wall', 'runtime_error', 'oom', 'pass'):
            for first in (None, 2, 9):
                with self.subTest(status=status, first=first):
                    packed = io.BytesIO()
                    if first is not None:
                        with gzip.GzipFile(fileobj=packed, mode='wb') as stream:
                            stream.write(f'{first}\n'.encode())
                            stream.flush()
                            truncated = packed.getvalue()
                    else:
                        truncated = b''
                    captured = (humanevalplus.CANDIDATE_PAYLOAD + base64.b64encode(truncated) + b'\n'
                                if truncated else b'')

                    def launch(source, **kwargs):
                        if kwargs.get('reference_ready'):
                            return dict(passed=status == 'pass', status=status, captured_stdout=captured)
                        return run_fixture(source, **kwargs)

                    with patch.object(humanevalplus, 'execute', side_effect=launch) as execute:
                        result = humanevalplus._differential_grade(task()['source'], '[]', '', expected)
                    self.assertEqual(execute.call_count, 1 if first is None and status != 'pass' else 2)
                    wrong = status == 'pass' or first == 9
                    self.assertEqual(result['status'], 'wrong_answer' if wrong else status)
                    reason = ('wrong_before_failure' if first == 9 and status != 'pass' else
                              'missing_outputs' if status == 'pass' and first != 9 else None)
                    self.assertEqual(result.get('status_reason'), reason)

    def test_judge_failure_is_infrastructure_and_garbage_candidate_output_is_wrong(self):
        fixture = task()
        answer = {'content': 'def solve(x): return x + 1'}
        real = run_fixture
        calls = []

        def broken_judge(source, **kwargs):
            calls.append(kwargs)
            result = real(source, **kwargs)
            if 'JUDGE_VERDICT' in source:
                result.update(status='timeout_cpu', passed=False, stdout='')
            return result

        with patch.object(humanevalplus, 'execute', side_effect=broken_judge):
            score = humanevalplus.grade(fixture, answer)
        self.assertEqual(score['status'], 'infra_error')
        self.assertEqual(score['execution']['status_reason'], 'judge_failed')
        self.assertFalse(score['functional_pass'])

        def garbage(source, **kwargs):
            result = real(source, **kwargs)
            if kwargs.get('reference_ready'):
                result['captured_stdout'] = b'CANDIDATE_PAYLOAD !!!notbase64\n'
            return result

        with patch.object(humanevalplus, 'execute', side_effect=garbage):
            score = humanevalplus.grade(fixture, answer)
        self.assertEqual(score['status'], 'wrong_answer')
        self.assertEqual(score['execution']['status_reason'], 'missing_outputs')
        self.assertFalse(score['functional_pass'])

    def test_recognized_invalid_base64_is_invalid_candidate_output(self):
        with patch.object(humanevalplus, 'execute', return_value={
            'status': 'pass', 'passed': True, 'captured_stdout': b'CANDIDATE_PAYLOAD A\n',
        }) as execute:
            score = humanevalplus._differential_grade(task()['source'], '[]', '', gzip.compress(b'2\n'))
        self.assertEqual(score['status'], 'wrong_answer')
        self.assertEqual(score['status_reason'], 'invalid_candidate_output')
        execute.assert_called_once()

    def test_find_zero_uses_residual_oracle_without_generating_or_caching_reference(self):
        fixture = task('    raise RuntimeError("should not execute")')
        fixture['source'].update(entry_point='find_zero', base_input=[[[1, 2]]], plus_input=[])
        with patch.object(humanevalplus, 'execute', side_effect=run_fixture) as execute:
            good = humanevalplus.grade(fixture, {'content': 'def find_zero(xs): return -0.5'})
            wrong = humanevalplus.grade(fixture, {'content': 'def find_zero(xs): return 0'})
        self.assertEqual([good['status'], wrong['status']], ['pass', 'wrong_answer'])
        self.assertIsNone(good['reference_cache_key'])
        self.assertIsNone(good['reference_payload_sha256'])
        self.assertIsNone(wrong['reference_payload_sha256'])
        self.assertEqual(list(self.cache.iterdir()), [])
        self.assertEqual(execute.call_count, 2)

    def test_full_slow_tasks_have_independent_reference_and_candidate_runs(self):
        tasks = humanevalplus.load()
        for index in (139, 163):
            with self.subTest(task=tasks[index]['id']):
                fixture = tasks[index]
                row = fixture['source']
                with patch.object(humanevalplus, 'execute', side_effect=run_fixture) as execute:
                    score = humanevalplus.grade(
                        fixture, {'content': row['prompt'] + row['canonical_solution']},
                    )
                self.assertTrue(score['functional_pass'])
                self.assertEqual(score['input_cases'], len(row['base_input']) + len(row['plus_input']))
                reference, candidate, judge = execute.call_args_list
                self.assertTrue(reference.kwargs['capture_reference'])
                self.assertEqual(candidate.kwargs['reference_ready'], 'REFERENCE_READY')
                for call in (reference, candidate, judge):
                    self.assertEqual(
                        {key: call.kwargs[key] for key in ('cpu_seconds', 'timeout', 'memory_mib')},
                        {'cpu_seconds': 60, 'timeout': 90, 'memory_mib': 1024},
                    )


class FullReferenceVerificationTests(unittest.TestCase):
    def test_verifier_checks_every_plus_canonical_and_accepts_only_documented_exception(self):
        def grade(fixture, answer):
            row = fixture['source']
            self.assertEqual(answer['content'], row['prompt'] + row['canonical_solution'])
            if fixture['id'] == 'HumanEval/32':
                return {'status': 'wrong_answer', 'functional_pass': False}
            return {'status': 'pass', 'functional_pass': True}

        with (patch('bench.verify_references.grade', side_effect=grade) as grader,
              contextlib.redirect_stdout(io.StringIO()) as output):
            verify_humanevalplus()
        self.assertEqual({call.args[0]['id'] for call in grader.call_args_list},
                         {f'HumanEval/{index}' for index in range(164)})
        self.assertEqual(grader.call_count, 164)
        self.assertIn('163/164 (known exception HumanEval/32)', output.getvalue())

        def fail_one(fixture, answer):
            if fixture['id'] == 'HumanEval/139':
                return {'status': 'infra_error', 'functional_pass': False}
            return grade(fixture, answer)

        with patch('bench.verify_references.grade', side_effect=fail_one):
            with self.assertRaisesRegex(AssertionError, 'HumanEval/139'):
                verify_humanevalplus()

    def test_documented_canonical_find_zero_residual_failures(self):
        row = humanevalplus.load()[32]['source']
        namespace = {}
        exec(row['prompt'] + row['canonical_solution'], namespace)
        failures = []
        for index, (coefficients,) in enumerate(row['base_input'] + row['plus_input']):
            root = namespace['find_zero'](coefficients)
            residual = abs(sum(coeff * math.pow(root, j) for j, coeff in enumerate(coefficients)))
            if residual > row['atol']:
                failures.append(index)
        self.assertEqual(failures, [219, 277, 285, 499, 716, 750, 794])


class CandidateCaptureTests(unittest.TestCase):
    def test_partial_chunk_preserves_wall_cpu_and_oom_status(self):
        for returncode, wall_timeout, stderr, expected in (
            (-signal.SIGKILL, True, b'', 'timeout_wall'),
            (-signal.SIGXCPU, False, b'', 'timeout_cpu'),
            (-signal.SIGKILL, False, b'  File "candidate", line 1\nMemoryError\n', 'oom'),
        ):
            with self.subTest(expected=expected):
                prefix = humanevalplus.CANDIDATE_PAYLOAD

                def launch(command, **kwargs):
                    import re
                    source = Path(command[command.index('/work/candidate.py') - 1]).read_text()
                    started = re.search(r'BENCH_STARTED_[0-9a-f]+', source)[0].encode()
                    kwargs['stderr'].write(stderr)
                    kwargs['stderr'].flush()
                    return SimpleNamespace(
                        stdout=io.BytesIO(started + b'\nREADY\n' + prefix + b'A' * (2**20 + 1)),
                        wait=lambda **kwargs: returncode, returncode=returncode, pid=999,
                    )

                def read(pipe, capture, deadline):
                    capture.extend(pipe.read())
                    if wall_timeout:
                        raise subprocess.TimeoutExpired('fixture', 0)

                with (patch.object(sandbox.shutil, 'which', return_value='bwrap'),
                      patch.object(sandbox.subprocess, 'Popen', side_effect=launch),
                      patch.object(sandbox.os, 'killpg'),
                      patch.object(sandbox, '_read_reference_stdout', side_effect=read)):
                    result = sandbox.execute('pass', capture_reference=True,
                                             candidate_chunk_prefix=prefix, reference_ready='READY')
                self.assertEqual(result['status'], expected, result)
                self.assertEqual(result['timeout'], wall_timeout)
                self.assertEqual(result['captured_stdout'], b'')

    def test_prefix_and_malformed_chunk_diagnostics_keep_newlines(self):
        prefix = humanevalplus.CANDIDATE_PAYLOAD
        for line in (b'C', b'CAND', prefix, prefix + b'A', prefix + b'====', prefix + b'!'):
            for framing in (b'', b'\n'):
                with self.subTest(line=line, framing=framing):
                    capture = sandbox._CandidateCapture(prefix)
                    capture.extend(line + b'\n' + framing + prefix[:4])
                    capture.extend(prefix[4:] + b'YQ==\nnext diagnostic\n')
                    capture.finish()
                    self.assertEqual(capture.diagnostics, line + b'\nnext diagnostic\n')
                    self.assertEqual(capture.chunks, prefix + b'YQ==\n')

    def test_chunk_separators_do_not_hide_candidate_diagnostics(self):
        prefix = humanevalplus.CANDIDATE_PAYLOAD
        capture = sandbox._CandidateCapture(prefix)
        capture.extend(b'ready\n\nhello')
        for _ in range(16001):
            capture.extend(b'\n' + prefix[:4])
            capture.extend(prefix[4:] + b'YQ==\n')
        capture.extend(b'late diagnostic\n')
        capture.finish()
        self.assertEqual(capture.diagnostics, b'ready\n\nhello\nlate diagnostic\n')
        self.assertEqual(capture.chunks, (prefix + b'YQ==\n') * 16001)


class ReferenceValueTests(unittest.TestCase):
    def test_numpy_float_subclass_and_other_scalar_types_keep_numpy_tags(self):
        class Generic:
            __module__ = 'numpy'

            def tobytes(self):
                return b'\x00' * self.dtype.itemsize

        for base, char, kind, dtype_str, size in (
            (float, 'd', 'f', '<f8', 8), (int, 'i', 'i', '<i4', 4),
        ):
            dtype = SimpleNamespace(char=char, kind=kind, str=dtype_str, itemsize=size)
            scalar = type('Scalar', (base, Generic), {'__module__': 'numpy', 'dtype': dtype})
            numpy = SimpleNamespace(generic=Generic, dtype=lambda spec: dtype,
                                    frombuffer=lambda raw, dtype: [scalar(0)])
            with self.subTest(dtype=dtype_str), patch.dict(sys.modules, numpy=numpy):
                packed = reference_values.encode(scalar(0))
                self.assertIn(f'"numpy":["{char}","{dtype_str}"', packed)
                self.assertIs(type(reference_values.decode(packed)), scalar)

    def test_lossless_nested_sequence_types_and_unbounded_ints(self):
        large = -(10 ** 5000)
        value = [None, True, 3, ('tuple', [large, b'bytes']), {(1,): {'float': ['a\x00é']}}]
        self.assertEqual(reference_values.decode(reference_values.encode(value)), value)

    def test_normalizes_subclass_dict_keys_and_keeps_bool_type(self):
        class Key(str):
            def __str__(self):
                raise AssertionError('key override invoked')

        restored = reference_values.decode(reference_values.encode({Key('key'): True}))
        self.assertIs(type(next(iter(restored))), str)
        self.assertIs(restored['key'], True)

    def test_numpy_arrays_stay_unsupported_instead_of_becoming_builtin_values(self):
        array = type('ndarray', (), {'__module__': 'numpy'})
        numpy = SimpleNamespace(ndarray=array, generic=type('generic', (), {}))
        with patch.dict(sys.modules, numpy=numpy), self.assertRaises(TypeError):
            reference_values.encode(array())

    def test_exact_float_bits_including_nan_payload_and_signed_zero(self):
        numbers = [0.0, -0.0, 1.2345678901234567, math.ulp(0.0), math.inf, -math.inf]
        numbers.append(struct.unpack('>d', bytes.fromhex('fff8000000001234'))[0])
        restored = reference_values.decode(reference_values.encode(numbers))
        self.assertEqual(struct.pack('>7d', *restored), struct.pack('>7d', *numbers))

    def test_decoder_rejects_unknown_tags(self):
        with self.assertRaisesRegex(ValueError, 'Unknown reference value tag'):
            reference_values.decode('{"call":"import os"}')


class LiveHumanEvalPlusTests(unittest.TestCase):
    """Real bubblewrap: reference generation, cache reuse, candidate verdicts, isolation."""

    @classmethod
    def setUpClass(cls):
        probe = sandbox.execute('pass')
        if probe.get('status_reason') == 'sandbox_not_started':
            raise unittest.SkipTest(probe['stderr'].strip() or 'sandbox unavailable')

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.cache = Path(directory.name)
        patcher = patch.dict(os.environ, {'BENCH_HUMANEVALPLUS_CACHE_DIR': str(self.cache)})
        patcher.start()
        self.addCleanup(patcher.stop)
        from bench.suites import load_suite
        self.task = next(t for t in load_suite('humanevalplus') if t['id'] == 'HumanEval/2')
        self.row = self.task['source']

    def grade(self, code):
        return humanevalplus.grade(self.task, {'content': code})

    def test_canonical_passes_wrong_fails_and_the_cache_is_reused(self):
        canonical = self.grade(self.row['prompt'] + self.row['canonical_solution'])
        self.assertTrue(canonical['functional_pass'], canonical)
        entry = self.cache / f"{canonical['reference_cache_key']}.ref"
        data = entry.read_bytes()
        wrong = self.grade('def truncate_number(number):\n    return number + 1\n')
        self.assertEqual(wrong['status'], 'wrong_answer')
        self.assertEqual(wrong['reference_cache_key'], canonical['reference_cache_key'])
        self.assertEqual(entry.read_bytes(), data)

    def test_candidate_process_has_no_canonical_source_or_cache_file(self):
        probe = (
            'import __main__, os\n'
            'text = repr(vars(__main__))\n'
            'assert "canonical" not in text and "return number % 1.0" not in text, "source leaked"\n'
            'visible = [name for top in ("/work", "/tmp", "/home") if os.path.isdir(top)\n'
            '           for _, _, names in os.walk(top) for name in names if name.endswith(".ref")]\n'
            'assert not visible, visible\n'
            'def truncate_number(number):\n'
            '    return number % 1.0\n'
        )
        score = self.grade(probe)
        self.assertTrue(score['functional_pass'], score['execution'])

    def test_candidate_cannot_see_or_tamper_with_the_expected_values_or_comparison(self):
        for body in (
            'import __main__\n    __main__.compare = lambda out, expected, atol: atol\n    return 5.0',
            'import __main__\n    __main__.decode = lambda line: 5.0\n    __main__.encode = lambda value: "5.0"\n    return 5.0',
            'import __main__\n    assert not {"expected", "compare", "judge"} & set(vars(__main__))\n    return number % 1.0 + 1',
        ):
            with self.subTest(body=body.splitlines()[-1]):
                score = self.grade(f'def truncate_number(number):\n    {body}\n')
                self.assertEqual(score['status'], 'wrong_answer', score['execution'])
        probe = self.grade('def truncate_number(number):\n    import __main__\n'
                           '    assert not {"expected", "compare"} & set(vars(__main__)), "leaked"\n'
                           '    return number % 1.0\n')
        self.assertTrue(probe['functional_pass'], probe['execution'])

    def test_numpy_scalars_and_output_floods_are_graded_not_infrastructure(self):
        scalar = self.grade('def truncate_number(number):\n    import numpy as np\n'
                            '    return np.float64(number % 1.0)\n')
        self.assertTrue(scalar['functional_pass'], scalar['execution'])
        flood = self.grade('def truncate_number(number):\n    print("x" * (70 * 1024 ** 2))\n    return number % 1.0\n')
        self.assertEqual(flood['status'], 'runtime_error')
        self.assertEqual(flood['execution']['status_reason'], 'output_limit_exceeded')
        unsupported = self.grade('def truncate_number(number):\n    return {number}\n')
        self.assertEqual(unsupported['status'], 'wrong_answer')

    def test_wrong_answer_before_a_timeout_or_crash_is_still_wrong_answer(self):
        state = ('def truncate_number(number):\n    global calls\n    calls = globals().get("calls", 0) + 1\n'
                 '    if calls == 1:\n        return number % 1.0 + 1\n{tail}')
        with patch.dict(humanevalplus.LIMITS, timeout=10, cpu_seconds=1):
            looping = self.grade(state.format(tail='    while True:\n        pass\n'))
            crashing = self.grade(state.format(tail='    raise ValueError("later")\n'))
            fine_then_crash = self.grade(
                'def truncate_number(number):\n    global calls\n    calls = globals().get("calls", 0) + 1\n'
                '    if calls == 2:\n        raise ValueError("later")\n    return number % 1.0\n')
            loop_at_start = self.grade('def truncate_number(number):\n    while True:\n        pass\n')
        for score in (looping, crashing):
            self.assertEqual(score['status'], 'wrong_answer', score['execution'])
            self.assertEqual(score['execution']['status_reason'], 'wrong_before_failure')
        self.assertEqual(fine_then_crash['status'], 'runtime_error')
        self.assertEqual(loop_at_start['status'], 'timeout_cpu')

    def test_candidate_stdout_diagnostics_are_kept_without_the_output_chunks(self):
        score = self.grade('def truncate_number(number):\n    print("diagnostic line")\n    return number % 1.0\n')
        self.assertTrue(score['functional_pass'])
        self.assertIn('diagnostic line', score['execution']['stdout'])
        self.assertNotIn('CANDIDATE_PAYLOAD', score['execution']['stdout'])

    def test_reference_that_times_out_is_reference_failed_and_never_runs_the_candidate(self):
        fixture = task('    while True:\n        pass\n')
        fixture['source']['prompt'] = 'def solve(x):\n'
        calls = []
        real = humanevalplus.execute
        with (patch.dict(humanevalplus.LIMITS, timeout=3, cpu_seconds=1),
              patch.object(humanevalplus, 'execute', side_effect=lambda s, **k: (calls.append(k), real(s, **k))[1])):
            score = humanevalplus.grade(fixture, {'content': 'def solve(x): return x + 1'})
        self.assertEqual(score['status'], 'infra_error')
        self.assertEqual(score['execution']['status_reason'], 'reference_failed')
        self.assertEqual(len(calls), 2)
        self.assertTrue(calls[1]['capture_reference'])
        self.assertTrue(list(self.cache.glob('*.ref')) == [])

    def test_reference_is_generated_in_its_own_sandbox_run(self):
        calls = []
        real = humanevalplus.execute

        def spy(source, **kwargs):
            phase = ('probe' if 'platform.python_version()' in source else
                     'candidate' if 'reference_ready' in kwargs else
                     'reference' if kwargs.get('capture_reference') else 'judge')
            calls.append(phase)
            return real(source, **kwargs)

        with patch.object(humanevalplus, 'execute', side_effect=spy):
            self.grade(self.row['prompt'] + self.row['canonical_solution'])
            self.grade(self.row['prompt'] + self.row['canonical_solution'])
        self.assertEqual(calls, ['probe', 'reference', 'candidate', 'judge', 'candidate', 'judge'])


class ReferenceCaptureTests(unittest.TestCase):
    def test_capture_oserror_is_infrastructure_and_size_error_uses_capture_failure(self):
        for error, expected in (
            (OSError('pipe read failed'), ('infra_error', 'capture_failed')),
            (ValueError('too large'), ('runtime_error', 'output_limit_exceeded')),
        ):
            with (self.subTest(error=error), patch.object(sandbox.shutil, 'which', return_value='bwrap'),
                  patch.object(sandbox.subprocess, 'Popen') as popen,
                  patch.object(sandbox.os, 'killpg') as kill,
                  patch.object(sandbox, '_read_reference_stdout', side_effect=error)):
                result = sandbox.execute('pass', capture_reference=True,
                                         capture_failure=('runtime_error', 'output_limit_exceeded'))
                self.assertEqual((result['status'], result['status_reason']), expected)
                self.assertEqual(result['stderr'], str(error))
                self.assertFalse(result['passed'])
                kill.assert_called_once()
                popen.return_value.wait.assert_called_once_with()
                popen.return_value.stdout.close.assert_called_once_with()

    def test_capture_eof_gets_one_second_reaping_allowance_past_deadline(self):
        started = 'BENCH_STARTED_fixture'
        completed = 'BENCH_COMPLETE_fixture'

        def read_eof(pipe, output, deadline):
            output.extend(f'{started}\n{completed}\n'.encode())

        with (patch.object(sandbox.shutil, 'which', return_value='bwrap'),
              patch.object(sandbox.subprocess, 'Popen') as popen,
              patch.object(sandbox.secrets, 'token_hex', return_value='fixture'),
              patch.object(sandbox.time, 'monotonic', side_effect=(0, 11, 11)),
              patch.object(sandbox, '_read_reference_stdout', side_effect=read_eof)):
            proc = popen.return_value
            proc.returncode = 0

            result = sandbox.execute('pass', capture_reference=True, timeout=10)
        self.assertTrue(result['passed'])
        self.assertGreaterEqual(proc.wait.call_args.kwargs['timeout'], 1.0)

    def test_capture_without_eof_at_deadline_times_out_without_reaping_allowance(self):
        read_fd, write_fd = os.pipe()
        with (os.fdopen(read_fd, 'rb') as pipe, os.fdopen(write_fd, 'wb'),
              patch.object(sandbox.shutil, 'which', return_value='bwrap'),
              patch.object(sandbox.subprocess, 'Popen') as popen,
              patch.object(sandbox.os, 'killpg'),
              patch.object(sandbox.time, 'monotonic', side_effect=(0, 10, 10))):
            proc = popen.return_value
            proc.returncode = -9
            proc.stdout = pipe
            result = sandbox.execute('pass', capture_reference=True, timeout=10)
        self.assertTrue(result['timeout'])
        proc.wait.assert_called_once_with()

    def test_reference_capture_enforces_its_limit(self):
        read_fd, write_fd = os.pipe()
        with os.fdopen(read_fd, 'rb') as pipe, os.fdopen(write_fd, 'wb') as output:
            output.write(b'too large')
            output.flush()
            with (patch.object(sandbox, 'REFERENCE_CAPTURE_LIMIT', 3),
                  self.assertRaisesRegex(ValueError, 'exceeds capture limit')):
                sandbox._read_reference_stdout(pipe, bytearray(), time.monotonic() + 1)

    def test_capture_exceeds_diagnostic_cap_and_checks_full_completion(self):
        data = b'REFERENCE_PAYLOAD ' + b'A' * 40000 + b'\n'

        def launch(command, *, stdout, **kwargs):
            self.assertEqual(stdout, sandbox.subprocess.PIPE)
            bootstrap = Path(command[command.index('/work/candidate.py') - 1]).read_text()
            markers = [line.rsplit("'", 2)[1].encode() for line in bootstrap.splitlines()
                       if line.startswith("print('BENCH_")]
            read_fd, write_fd = os.pipe()

            def write():
                with os.fdopen(write_fd, 'wb') as output:
                    output.write(markers[0] + b'\n' + data + markers[1] + b'\n')

            writer = threading.Thread(target=write)
            writer.start()
            self.addCleanup(writer.join, 5)
            return SimpleNamespace(stdout=os.fdopen(read_fd, 'rb'), returncode=0, wait=lambda timeout: 0)

        with (patch.object(sandbox.shutil, 'which', return_value='bwrap'),
              patch.object(sandbox.subprocess, 'Popen', side_effect=launch)):
            result = sandbox.execute('pass', capture_reference=True)
        self.assertTrue(result['passed'])
        self.assertIn(data, result['captured_stdout'])
        self.assertEqual(len(result['stdout']), 16000)


@unittest.skipUnless(os.environ.get('BENCH_FULL_REFERENCE_SWEEP'), 'set BENCH_FULL_REFERENCE_SWEEP=1 (slow: cold reference generation for 163 tasks)')
class FullWrongAnswerSweep(unittest.TestCase):
    def test_a_trivially_wrong_body_fails_every_differential_task(self):
        from bench.suites import load_suite
        with tempfile.TemporaryDirectory() as cache, patch.dict(os.environ, {'BENCH_HUMANEVALPLUS_CACHE_DIR': cache}):
            for fixture in load_suite('humanevalplus'):
                row = fixture['source']
                if row['entry_point'] == 'find_zero':
                    continue
                wrong = row['prompt'] + '    return None\n'
                score = humanevalplus.grade(fixture, {'content': wrong})
                self.assertIn(score['status'], ('wrong_answer', 'runtime_error'), (fixture['id'], score['status']))
                self.assertFalse(score['functional_pass'], fixture['id'])
