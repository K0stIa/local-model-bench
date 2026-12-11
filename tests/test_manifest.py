from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from bench.__main__ import main
from bench.assist_mini import load as load_assist_mini
from bench.metadata import git_state, source_digest


ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / 'profiles/twil-nonthinking-2048.json'
DATASET_FILES = {
    'humaneval': 'data/humaneval/HumanEval.jsonl.gz',
    'humanevalplus': 'data/humanevalplus/HumanEvalPlus.jsonl.gz',
    'bfcl': 'data/bfcl/subset.jsonl',
}


def runtime_config():
    return {
        'revision': 'fixture-revision',
        'quantization': 'Q4_K_M',
        'runtime_version': 'fixture-build',
        'llama_cpp_commit': 'a' * 40,
        'backend': 'Vulkan',
        'build_flags': {'GGML_VULKAN': True},
        'mesa_radv_version': 'fixture-driver',
        'flags': {
            'ctx_size': 4096, 'slots': 1, 'flash_attention': True,
            'batch_size': 256, 'ubatch_size': 128, 'n_gpu_layers': 999,
        },
        'kv': {'k': 'q8_0', 'v': 'q8_0'},
        'mtp': {'mode': 'none', 'draft_min': 0, 'draft_max': 0},
        'sampling_defaults': {
            'samplers': ['penalties', 'top_k', 'top_p', 'min_p', 'temperature'],
            'top_k': 40, 'top_p': 0.95, 'min_p': 0.05, 'repeat_last_n': 64,
            'repeat_penalty': 1.0, 'presence_penalty': 0.0, 'frequency_penalty': 0.0,
        },
        'reasoning_mode': 'native',
        'chat_template': 'fixture-template',
    }


class ManifestTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.gguf = self.directory / 'tiny.gguf'
        self.gguf.write_bytes(b'GGUF-fake')
        self.server = self.directory / 'llama-server'
        self.server.write_bytes(b'fixture binary, deliberately not executable')
        self.config = self.directory / 'config.json'
        self.runtime = self.directory / 'runtime-manifest.json'

    def build_command(self, config=None):
        self.config.write_text(json.dumps(config if config is not None else runtime_config()))
        return subprocess.run(
            [sys.executable, '-B', '-m', 'bench.manifest', 'build',
             '--gguf', str(self.gguf), '--server-bin', str(self.server),
             '--config', str(self.config)],
            cwd=ROOT, capture_output=True, text=True, check=False,
        )

    def build(self, config=None):
        built = self.build_command(config)
        self.assertEqual(built.returncode, 0, built.stderr)
        self.runtime.write_text(built.stdout)
        return json.loads(built.stdout)

    def run_args(self, output, *, suite='assist-mini', limit=10, profile=PROFILE):
        return [
            'bench', 'run', '--endpoint', 'http://127.0.0.1:18081/v1', '--model', 'M',
            '--suite', suite, '--limit', str(limit), '--seed', '42',
            '--profile', str(profile), '--timeout', '180', '--budget', '14400',
            '--output', str(output),
        ]

    def run_fixture(self, output, *, suite='assist-mini', limit=10, extra=(),
                    profile=PROFILE):
        argv = self.run_args(output, suite=suite, limit=limit, profile=profile)
        with (
            patch.object(sys, 'argv', argv + list(extra)),
            patch('bench.__main__.ensure_idle', return_value=None),
            patch('bench.__main__.complete', return_value={
                'choices': [{'finish_reason': 'stop', 'message': {'content': 'fixture'}}],
                'model': 'tiny.gguf', 'timings': {'predicted_per_second': 1},
            }) as complete,
            patch('bench.__main__.grade', return_value={
                'functional_pass': False, 'strict_pass': False, 'status': 'wrong_answer',
            }),
            patch('bench.sandbox.execute', side_effect=self.probe),
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()) as stderr,
        ):
            main()
        rows = [json.loads(line) for line in output.read_text().splitlines()]
        self.assertEqual([call.args[1] for call in complete.call_args_list],
                         [row['request'] for row in rows[1:]])
        return rows, stderr.getvalue()

    @staticmethod
    def probe(source):
        numpy = types.SimpleNamespace(__version__='1.26.4', allclose=lambda a, b: a == b)
        with patch.dict(sys.modules, {'numpy': numpy}), redirect_stdout(io.StringIO()) as out:
            exec(source, {})
        return {'passed': True, 'stdout': out.getvalue()}

    def test_build_hashes_local_gguf_and_binary_and_identifies_runtime(self):
        built = self.build()
        self.assertEqual(built, self.build())
        self.assertEqual(built, {
            **runtime_config(),
            'model_file': 'tiny.gguf',
            'size_bytes': len(b'GGUF-fake'),
            'sha256': hashlib.sha256(b'GGUF-fake').hexdigest(),
            'runtime_binary_sha256': hashlib.sha256(self.server.read_bytes()).hexdigest(),
        })
        self.assertNotIn(str(self.directory), self.runtime.read_text())

    def test_one_changed_gguf_byte_changes_only_gguf_hash(self):
        original = self.build()
        changed = b'GGUF-Fake'
        self.gguf.write_bytes(changed)
        updated = self.build()
        self.assertNotEqual(original['sha256'], updated['sha256'])
        self.assertEqual(updated, {**original, 'sha256': hashlib.sha256(changed).hexdigest()})

    def test_build_rejects_missing_server_flag_and_empty_gguf(self):
        self.gguf.write_bytes(b'')
        config = runtime_config()
        del config['flags']['ubatch_size']
        rejected = self.build_command(config)
        self.assertEqual(rejected.returncode, 2)
        self.assertEqual(rejected.stdout, '')
        self.assertIn('runtime_manifest.flags.ubatch_size is missing', rejected.stderr)
        self.assertIn('runtime_manifest.size_bytes', rejected.stderr)

    def test_two_ten_case_run_manifests_match_except_creation_time(self):
        built = self.build()
        extra = ('--runtime-manifest', str(self.runtime), '--require-full-manifest')
        first, first_stderr = self.run_fixture(self.directory / 'first.jsonl', extra=extra)
        second, second_stderr = self.run_fixture(self.directory / 'second.jsonl', extra=extra)
        self.assertEqual(first_stderr + second_stderr, '')
        for rows in (first, second):
            self.assertEqual(len(rows), 11)
            manifest = rows[0]
            self.assertTrue(manifest.pop('created_utc'))
            self.assertEqual(manifest['runtime_manifest'], built)
            self.assertEqual(manifest['runtime_manifest_sha256'],
                             hashlib.sha256(self.runtime.read_bytes()).hexdigest())
        self.assertEqual(first[0], second[0])

    def test_one_server_flag_changes_corresponding_run_manifest_fields(self):
        self.build()
        extra = ('--runtime-manifest', str(self.runtime), '--require-full-manifest')
        first, _ = self.run_fixture(self.directory / 'first.jsonl', extra=extra)
        config = runtime_config()
        config['flags']['flash_attention'] = False
        self.build(config)
        second, _ = self.run_fixture(self.directory / 'second.jsonl', extra=extra)
        before, after = first[0], second[0]
        self.assertNotEqual(before['runtime_manifest_sha256'], after['runtime_manifest_sha256'])
        before['runtime_manifest']['flags']['flash_attention'] = False
        before['runtime_manifest_sha256'] = after['runtime_manifest_sha256']
        before['created_utc'] = after['created_utc']
        self.assertEqual(before, after)

    def test_manifest_captures_request_settings_and_records_seed_for_every_attempt(self):
        self.build()
        profile = self.directory / 'profile.json'
        profile.write_text(json.dumps({
            'seed': 17, 'top_p': 0.9, 'top_k': 20, 'max_tokens': 2048,
            'reasoning_effort': 'low', 'chat_template_kwargs': {'enable_thinking': False},
        }))
        rows, _ = self.run_fixture(
            self.directory / 'repeats.jsonl', suite='humanevalplus', limit=2, profile=profile,
            extra=('--runtime-manifest', str(self.runtime), '--require-full-manifest',
                   '--repeat', '2'),
        )
        manifest = rows[0]
        self.assertEqual(manifest['seed'], 42)
        self.assertEqual(manifest['generation'], {
            'temperature': 0, **json.loads(profile.read_text()),
        })
        self.assertEqual(len(rows[1:]), 4)
        self.assertEqual(manifest['attempts'], [
            {'task': row['task'], 'repeat': row['repeat'], 'seed': 17, 'sampling_seed': 17} for row in rows[1:]
        ])
        for row in rows[1:]:
            self.assertEqual(row['request']['seed'], 17)
        self.assertEqual(manifest['python'], platform.python_version())
        self.assertEqual(manifest['sandbox_python'], platform.python_version())
        self.assertEqual(manifest['numpy'], '1.26.4')
        self.assertEqual(manifest['source_sha256'], source_digest(ROOT))
        self.assertEqual({key: manifest[key] for key in git_state(ROOT)}, git_state(ROOT))
        for name, filename in DATASET_FILES.items():
            self.assertEqual(manifest['dataset_sha256'][name],
                             hashlib.sha256((ROOT / filename).read_bytes()).hexdigest())
        assist_bytes = json.dumps(load_assist_mini(), ensure_ascii=False, sort_keys=True,
                                  separators=(',', ':')).encode()
        self.assertEqual(manifest['dataset_sha256']['assist-mini'],
                         hashlib.sha256(assist_bytes).hexdigest())

    def test_strict_run_rejects_missing_or_incomplete_manifest_before_requests(self):
        output = self.directory / 'must-not-exist.jsonl'
        argv = self.run_args(output, suite='humanevalplus', limit=164)
        for supplied in (False, True):
            with self.subTest(supplied=supplied):
                extra = ['--require-full-manifest']
                if supplied:
                    self.runtime.write_text(json.dumps({'model_file': 'tiny.gguf'}))
                    extra += ['--runtime-manifest', str(self.runtime)]
                with (
                    patch.object(sys, 'argv', argv + extra),
                    patch('bench.__main__.ensure_idle') as idle,
                    patch('bench.__main__.complete') as complete,
                    patch('bench.sandbox.execute') as preflight,
                    redirect_stderr(io.StringIO()) as stderr,
                    self.assertRaises(SystemExit) as rejected,
                ):
                    main()
                self.assertEqual(rejected.exception.code, 2)
                self.assertIn('incomplete run manifest', stderr.getvalue())
                self.assertIn('--runtime-manifest', stderr.getvalue())
                if supplied:
                    self.assertIn('runtime_manifest.llama_cpp_commit', stderr.getvalue())
                idle.assert_not_called()
                complete.assert_not_called()
                preflight.assert_not_called()
                self.assertFalse(output.exists())

    def test_strict_run_rejects_nonfinite_numbers_and_invalid_unicode_in_extensions(self):
        self.build()
        runtime = json.loads(self.runtime.read_text())
        profile = self.directory / 'profile.json'
        output = self.directory / 'must-not-exist.jsonl'
        argv = self.run_args(output, profile=profile)
        argv += ['--require-full-manifest', '--runtime-manifest', str(self.runtime)]
        for location, value in (
            ('profile', float('nan')), ('runtime', float('inf')), ('runtime', chr(0xD800)),
        ):
            with self.subTest(location=location, value=value):
                config = deepcopy(runtime)
                if location == 'runtime':
                    config['flags']['fixture_extension'] = value
                self.runtime.write_text(json.dumps(config))
                settings = {'fixture_extension': value} if location == 'profile' else {}
                profile.write_text(json.dumps(settings))
                with (
                    patch.object(sys, 'argv', argv),
                    patch('bench.__main__.ensure_idle') as idle,
                    redirect_stderr(io.StringIO()) as stderr,
                    self.assertRaises(SystemExit),
                ):
                    main()
                self.assertIn('must be representable as JSON', stderr.getvalue())
                idle.assert_not_called()
                self.assertFalse(output.exists())

    def test_strict_humanevalplus_rejects_missing_sandbox_numpy_version(self):
        self.build()
        output = self.directory / 'must-not-exist.jsonl'
        argv = self.run_args(output, suite='humanevalplus', limit=1)
        argv += ['--require-full-manifest', '--runtime-manifest', str(self.runtime)]
        with (
            patch.object(sys, 'argv', argv),
            patch('bench.__main__.ensure_idle') as idle,
            patch('bench.sandbox.execute', return_value={
                'passed': True, 'stdout': 'sandbox_python 3.12.3\n',
            }),
            redirect_stderr(io.StringIO()) as stderr,
            self.assertRaises(SystemExit),
        ):
            main()
        self.assertIn('manifest.numpy version missing', stderr.getvalue())
        idle.assert_not_called()
        self.assertFalse(output.exists())

    def test_overnight_legacy_invocation_warns_and_keeps_report_compatible(self):
        legacy = {
            'model_file': 'tiny.gguf', 'sha256': '1' * 64, 'size_bytes': 9,
            'runtime_version': 'fixture', 'runtime_binary_sha256': '2' * 64,
            'backend': 'Vulkan', 'flags': ['--ctx-size', '4096'],
            'kv': 'q8_0', 'mtp': False,
        }
        self.runtime.write_text(json.dumps(legacy))
        output = self.directory / 'overnight.jsonl'
        rows, stderr = self.run_fixture(output, suite='humanevalplus', limit=164,
                                        extra=('--runtime-manifest', str(self.runtime)))
        self.assertIn('warning: incomplete run manifest', stderr)
        self.assertIn('runtime_manifest.llama_cpp_commit', stderr)
        self.assertEqual(rows[0]['runtime_manifest'], legacy)
        self.assertEqual(rows[0]['profile'], json.loads(PROFILE.read_text()))
        self.assertEqual(rows[0]['seed'], 42)
        self.assertEqual(rows[0]['repeat'], 1)
        self.assertEqual(len(rows), 165)
        with patch.object(sys, 'argv', ['bench', 'report', str(output)]):
            with redirect_stdout(io.StringIO()) as report:
                main()
        self.assertEqual(json.loads(report.getvalue())['attempted'], 164)

    def test_default_run_without_runtime_manifest_warns_and_still_runs(self):
        rows, stderr = self.run_fixture(self.directory / 'legacy.jsonl', limit=1)
        self.assertIn('warning: incomplete run manifest', stderr)
        self.assertIsNone(rows[0]['runtime_manifest'])
        self.assertIsNone(rows[0]['runtime_manifest_sha256'])
        self.assertEqual(len(rows), 2)

    def test_strict_dry_run_checks_runtime_manifest_without_preflight_or_http(self):
        self.build()
        output = self.directory / 'dry.jsonl'
        argv = self.run_args(output, suite='humanevalplus', limit=10)
        argv += ['--require-full-manifest', '--runtime-manifest', str(self.runtime), '--dry-run']
        with (
            patch.object(sys, 'argv', argv),
            patch('bench.__main__.ensure_idle') as idle,
            patch('bench.sandbox.execute') as preflight,
            redirect_stdout(io.StringIO()) as stdout,
        ):
            main()
        self.assertEqual(len(json.loads(stdout.getvalue())['tasks']), 10)
        self.assertFalse(output.exists())
        preflight.assert_not_called()
        idle.assert_not_called()

    def test_expanded_audit_accepts_new_fields_and_still_enforces_published_settings(self):
        from scripts import summarize_expanded as audit

        self.build()
        tasks = [
            {'id': category, 'kind': 'bfcl', 'category': category, 'messages': []}
            for category in ('simple_python', 'multiple', 'irrelevance')
        ]
        output = self.directory / 'M' / 'full-bfcl.jsonl'
        with patch('bench.__main__.load_suite', return_value=tasks):
            rows, _ = self.run_fixture(
                output, suite='bfcl', limit=len(tasks),
                extra=('--runtime-manifest', str(self.runtime), '--require-full-manifest'),
            )
        with (
            patch.object(audit, 'MODELS', ('M',)),
            patch.object(audit, 'SUITES', {'bfcl': len(tasks)}),
            patch.object(audit, 'load_suite', return_value=tasks),
        ):
            summary = audit.audit(self.directory)
            self.assertEqual(summary['models']['M']['suites']['bfcl']['attempted'], len(tasks))
            for key, value in (('seed', 1), ('repeat', 2), ('profile', {})):
                with self.subTest(key=key):
                    changed = {**rows[0], key: value}
                    output.write_text('\n'.join(json.dumps(row) for row in [changed, *rows[1:]]))
                    with self.assertRaises(AssertionError):
                        audit.audit(self.directory)

    def test_json_schema_accepts_emitted_manifest_and_checks_required_keys_and_types(self):
        from bench.manifest import schema_errors

        self.build()
        rows, _ = self.run_fixture(
            self.directory / 'schema.jsonl', limit=1,
            extra=('--runtime-manifest', str(self.runtime), '--require-full-manifest'),
        )
        manifest = rows[0]
        schema = json.loads((ROOT / 'bench/manifest_schema.json').read_text())
        self.assertEqual(schema_errors(manifest, schema), [])
        integral_number = deepcopy(manifest)
        integral_number['runtime_manifest']['flags']['slots'] = 1.0
        self.assertEqual(schema_errors(integral_number, schema), [])
        for key in schema['required']:
            with self.subTest(missing=key):
                missing = dict(manifest)
                del missing[key]
                self.assertTrue(any(key in error for error in schema_errors(missing, schema)))
        for key in schema['$defs']['runtime']['required']:
            with self.subTest(missing_runtime_key=key):
                missing = deepcopy(manifest)
                del missing['runtime_manifest'][key]
                self.assertIn(f'manifest.runtime_manifest.{key} is missing',
                              schema_errors(missing, schema))
        for section, key in (('sampling_defaults', 'min_p'), ('mtp', 'draft_max')):
            with self.subTest(section=section, key=key):
                missing = deepcopy(manifest)
                del missing['runtime_manifest'][section][key]
                self.assertIn(f'manifest.runtime_manifest.{section}.{key} is missing',
                              schema_errors(missing, schema))
        for path, bad in (
            (('runtime_manifest', 'flags', 'slots'), True),
            (('runtime_manifest', 'flags', 'flash_attention'), 1),
            (('runtime_manifest', 'size_bytes'), 0),
            (('runtime_manifest', 'sha256'), 'wrong'),
            (('runtime_manifest', 'chat_template'), ''),
            (('dataset_sha256', 'bfcl'), None),
            (('generation', 'max_tokens'), '2048'),
            (('attempts', 0, 'seed'), '42'),
            (('git_dirty',), 0),
        ):
            with self.subTest(path=path):
                invalid = deepcopy(manifest)
                target = invalid
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = bad
                self.assertTrue(schema_errors(invalid, schema))

    def test_one_changed_dataset_file_byte_changes_only_its_dataset_hash(self):
        from bench.manifest import dataset_digests

        for filename in DATASET_FILES.values():
            path = self.directory / filename
            path.parent.mkdir(parents=True)
            path.write_bytes(b'abc')
        original = dataset_digests(self.directory)
        for name, filename in DATASET_FILES.items():
            with self.subTest(dataset=name):
                path = self.directory / filename
                path.write_bytes(b'abd')
                self.assertEqual(dataset_digests(self.directory), {
                    **original, name: hashlib.sha256(b'abd').hexdigest(),
                })
                path.write_bytes(b'abc')

    def test_assist_mini_digest_tracks_materialized_fixture_content(self):
        from bench.manifest import dataset_digests

        for filename in DATASET_FILES.values():
            path = self.directory / filename
            path.parent.mkdir(parents=True)
            path.write_bytes(b'fixture')
        before = dataset_digests(self.directory)
        tasks = load_assist_mini()
        tasks[0]['messages'][0]['content'] += '!'
        with patch('bench.assist_mini.load', return_value=tasks):
            after = dataset_digests(self.directory)
        self.assertNotEqual(before.pop('assist-mini'), after.pop('assist-mini'))
        self.assertEqual(before, after)


class SchemaKeywordCoverageTests(unittest.TestCase):
    SUPPORTED = {'$schema', '$id', 'title', 'description', '$defs', '$ref', 'type', 'const',
                 'required', 'properties', 'items', 'minLength', 'pattern', 'minimum',
                 'exclusiveMinimum'}

    def test_schema_uses_only_keywords_the_validator_implements(self):
        from bench.manifest import SCHEMA
        used = set()

        def walk(rule, in_properties=False):
            if not isinstance(rule, dict):
                return
            for key, value in rule.items():
                if in_properties:
                    walk(value)
                    continue
                used.add(key)
                if key in ('properties', '$defs'):
                    walk(value, in_properties=True)
                elif key == 'items':
                    walk(value)
            if not in_properties and '$ref' not in rule and rule is not SCHEMA:
                self.assertIn('type', rule, rule)

        walk(SCHEMA)
        self.assertLessEqual(used, self.SUPPORTED, used - self.SUPPORTED)

    def test_runtime_flags_require_gpu_offload(self):
        from bench.manifest import runtime_errors
        runtime = runtime_config()
        runtime.update(model_file='m.gguf', sha256='0' * 64, size_bytes=1,
                       runtime_binary_sha256='1' * 64)
        del runtime['flags']['n_gpu_layers']
        self.assertIn('runtime_manifest.flags.n_gpu_layers is missing', runtime_errors(runtime))
