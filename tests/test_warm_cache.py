import contextlib
import gzip
import io
import os
from pathlib import Path
import stat
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from bench import __main__ as cli, humanevalplus
from bench.core import select_tasks
from tests.test_humanevalplus_cache import task


class WarmCacheTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.directory = self.root / 'private' / 'cache'
        self.tasks = [dict(task(), id=f'fixture/{i}') for i in range(4)]

    def invoke(self, *flags, suite='humanevalplus'):
        stdout, stderr = io.StringIO(), io.StringIO()
        with (patch.object(sys, 'argv', ['bench', 'warm-cache', '--suite', suite, *flags]),
              patch.object(cli, 'load_suite', return_value=self.tasks),
              patch.object(cli, 'complete') as complete,
              contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr)):
            status = cli.main()
        complete.assert_not_called()
        return status, stdout.getvalue(), stderr.getvalue()

    def test_reference_key_changes_with_each_sandbox_version_and_probe_is_cached(self):
        key = lambda: humanevalplus._cache_key('fixture/0', 'inputs')
        launcher = Mock(return_value={'passed': True, 'stdout': 'sandbox_python 3.12.0\nnumpy 2.0.0\n'})
        self.addCleanup(humanevalplus._sandbox_versions.cache_clear)
        with patch.object(humanevalplus, 'execute', launcher):
            first = key()
            self.assertEqual(first, key())
            launcher.assert_called_once()
            for versions in ('sandbox_python 3.12.1\nnumpy 2.0.0\n', 'sandbox_python 3.12.0\nnumpy 2.0.1\n'):
                humanevalplus._sandbox_versions.cache_clear()
                launcher.return_value['stdout'] = versions
                self.assertNotEqual(first, key())

    def test_created_directories_are_private_and_preexisting_modes_preserved(self):
        old = os.umask(0o777)
        try:
            humanevalplus.prepare_cache(self.directory)
        finally:
            os.umask(old)
        for directory in (self.directory, self.directory.parent):
            self.assertEqual(stat.S_IMODE(directory.stat().st_mode), 0o700)
        self.directory.chmod(0o755)
        humanevalplus.prepare_cache(self.directory)
        self.assertEqual(stat.S_IMODE(self.directory.stat().st_mode), 0o755)
    def test_cold_then_warm_cache_uses_run_selection_and_grading_reuses_payload(self):
        payload = gzip.compress(b'2\n3\n', mtime=0)
        flags = ('--limit', '2', '--seed', '7', '--cache-dir', str(self.directory))
        selected = select_tasks(self.tasks, 2, 7)
        with (patch.object(humanevalplus, '_sandbox_versions', return_value=('3.12.0', '2.0.0')),
              patch.object(humanevalplus, '_generate_reference', return_value=(payload, None)) as generate,
              patch.object(humanevalplus, '_differential_grade',
                           return_value={'status': 'pass', 'passed': True}) as judge):
            code, cold, _ = self.invoke(*flags)
            self.assertEqual(code, 0)
            self.assertEqual([line.split(':')[0] for line in cold.splitlines()[:-1]],
                             [row['id'] for row in selected])
            self.assertIn('generated=2, already cached=0, failed=0', cold)
            code, warm, _ = self.invoke(*flags)
            self.assertEqual(code, 0)
            self.assertIn('generated=0, already cached=2, failed=0', warm)
            with patch.dict(os.environ, BENCH_HUMANEVALPLUS_CACHE_DIR=str(self.directory)):
                for row in selected:
                    self.assertTrue(humanevalplus.grade(row, {'content': ''})['functional_pass'])
            self.assertEqual(judge.call_count, 2)
        self.assertEqual(generate.call_count, 2)

    def test_cache_write_oserror_reports_failed_task_path_and_os_error(self):
        payload = gzip.compress(b'2\n3\n', mtime=0)
        with (patch.object(humanevalplus, '_cache_key', return_value='fixture'),
              patch.object(humanevalplus, '_generate_reference', return_value=(payload, None)),
              patch.object(humanevalplus, '_write_cache', side_effect=OSError('disk full'))):
            code, stdout, _ = self.invoke('--limit', '1', '--cache-dir', str(self.directory))
        self.assertEqual(code, 1)
        selected, = select_tasks(self.tasks, 1, 42)
        self.assertIn(f"{selected['id']}: failed", stdout)
        self.assertIn(f"{self.directory / 'fixture.ref'}: disk full", stdout)
        self.assertIn('generated=0, already cached=0, failed=1', stdout)
        self.assertFalse((self.directory / 'fixture.ref').exists())

    def test_warm_cache_rejects_missing_corrupt_or_unreadable_readback(self):
        payload = gzip.compress(b'2\n3\n', mtime=0)
        for readback, message in (
            (None, 'missing, invalid, or differs'),
            (b'other payload', 'missing, invalid, or differs'),
            (PermissionError('read denied'), 'read denied'),
        ):
            with (self.subTest(readback=readback),
                  patch.object(humanevalplus, '_cache_key', return_value='fixture'),
                  patch.object(humanevalplus, '_generate_reference', return_value=(payload, None)),
                  patch.object(humanevalplus, '_read_cache', side_effect=[None, None, readback])):
                code, stdout, _ = self.invoke('--limit', '1', '--cache-dir', str(self.directory))
                self.assertEqual(code, 1)
                self.assertIn(str(self.directory / 'fixture.ref'), stdout)
                self.assertIn(message, stdout)
                self.assertIn('generated=0, already cached=0, failed=1', stdout)

    @unittest.skipIf(os.geteuid() == 0, 'requires a non-root user')
    def test_unwritable_directory_fails_before_reference_work(self):
        self.directory.mkdir(parents=True, mode=0o500)
        with patch.object(humanevalplus, 'execute') as launcher:
            code, stdout, stderr = self.invoke('--cache-dir', str(self.directory))
        self.assertEqual((code, stdout), (1, ''))
        self.assertIn(str(self.directory), stderr)
        self.assertIn('write permission', stderr)
        launcher.assert_not_called()

    def test_one_task_failure_is_reported_and_next_task_is_generated(self):
        self.tasks[0]['source']['entry_point'] = 'find_zero'
        failure = {'status_reason': 'reference_failed', 'reference': {'stderr': 'fixture error'}}
        with (patch.dict(os.environ, BENCH_HUMANEVALPLUS_CACHE_DIR=str(self.directory)),
              patch.object(humanevalplus, '_sandbox_versions', return_value=('3.12.0', '2.0.0')),
              patch.object(humanevalplus, '_generate_reference', side_effect=[
                  (None, failure), (b'fixture', None), (b'fixture', None),
              ])):
            code, stdout, _ = self.invoke()
        self.assertEqual(code, 1)
        self.assertIn('fixture/0: no reference needed', stdout)
        self.assertIn('reference_failed (fixture error)', stdout)
        self.assertIn('generated=2, already cached=0, failed=1', stdout)

    def test_other_suite_needs_no_cache(self):
        code, stdout, stderr = self.invoke('--cache-dir', str(self.directory), suite='bfcl')
        self.assertEqual((code, stdout, stderr), (0, 'bfcl: no cache needed\n', ''))
        self.assertFalse(self.directory.exists())
