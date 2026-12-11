import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from bench.seeds import (
    MAX_SAMPLING_SEED, make_sampling_seed, make_selection_seed,
    parse_sampling_seeds, resolve_seeds,
)
import test_sampling_seeds as sampling_fixture


ROOT = Path(__file__).resolve().parents[1]


class SeedTypeTests(unittest.TestCase):
    def test_constructors_and_bounds(self):
        self.assertEqual(make_selection_seed(-1), -1)
        self.assertEqual(MAX_SAMPLING_SEED, 2**31 - 1)
        for value in (0, MAX_SAMPLING_SEED):
            self.assertEqual(make_sampling_seed(value), value)
        self.assertEqual(parse_sampling_seeds(f'{MAX_SAMPLING_SEED},0'), [MAX_SAMPLING_SEED, 0])
        for value in (-1, MAX_SAMPLING_SEED + 1):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    make_sampling_seed(value)
                with self.assertRaises(ValueError):
                    parse_sampling_seeds(f'2,{value}')
        with self.assertRaisesRegex(ValueError, 'unique'):
            parse_sampling_seeds('1,01')

    def test_resolution(self):
        self.assertEqual(resolve_seeds(), (42, [42]))
        self.assertEqual(resolve_seeds(legacy_seed=0, profile_seed=17), (0, [17]))
        self.assertEqual(resolve_seeds(selection_seed=9, profile_seed=0), (9, [0]))
        explicit = parse_sampling_seeds('0,3')
        self.assertEqual(resolve_seeds(sampling_seeds=explicit, profile_seed=17), (42, [0, 3]))
        for split in ({'selection_seed': 0}, {'sampling_seeds': explicit}):
            with self.assertRaisesRegex(ValueError, 'cannot be combined'):
                resolve_seeds(legacy_seed=0, **split)

    def test_manifest_seed_fields(self):
        fixture = sampling_fixture.SamplingSeedTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        manifest, *_ = fixture.fixture_run(
            '--selection-seed', '19', '--sampling-seeds', '7,0', '--repeat', '2', limit=2,
        )
        self.assertEqual(manifest['selection_seed'], 19)
        self.assertEqual(manifest['seed'], 19)
        self.assertEqual(manifest['sampling_seeds'], [7, 0])
        self.assertEqual(manifest['attempts'], [
            {'task': task, 'repeat': index, 'sampling_seed': seed, 'seed': seed}
            for index in range(2) for seed in (7, 0) for task in manifest['task_ids']
        ])

    def test_mypy_rejects_seed_mixups(self):
        mypy = shutil.which('mypy')
        uvx = '/home/kos/.local/bin/uvx'
        if mypy:
            command = [mypy]
        elif shutil.which(uvx):
            command = [uvx, 'mypy']
        else:
            self.skipTest('mypy and uvx are unavailable')

        imports = ('from bench.core import select_tasks\n'
                   'from bench.seeds import SamplingSeed, SelectionSeed, build_attempt_plan\n')
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            good = directory / 'good.py'
            bad = directory / 'bad.py'
            good.write_text(imports + 'select_tasks([], 1, SelectionSeed(1))\n'
                            'sampling_seeds: list[SamplingSeed] = [SamplingSeed(2)]\n'
                            'build_attempt_plan(["t1"], sampling_seeds, 1)\n')
            bad.write_text(imports + 'select_tasks([], 1, SamplingSeed(1))\n'
                           'selection_seeds: list[SelectionSeed] = [SelectionSeed(2)]\n'
                           'build_attempt_plan(["t1"], selection_seeds, 1)\n'
                           'build_attempt_plan(["t1"], [SelectionSeed(2)], 1)\n')

            def check(path):
                return subprocess.run(
                    [*command, '--strict', '--show-error-codes', '--no-color-output', '--cache-dir', str(directory / 'cache'), str(path)],
                    cwd=ROOT, env={**os.environ, 'MYPYPATH': str(ROOT)},
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                )

            valid = check(good)
            self.assertEqual(valid.returncode, 0, valid.stdout)
            invalid = check(bad)
            self.assertNotEqual(invalid.returncode, 0, invalid.stdout)
            for line in (3, 5):
                self.assertRegex(invalid.stdout, rf'bad\.py:{line}: error: .*\[arg-type\]', invalid.stdout)

    def test_ci_runs_unit_tests_and_strict_mypy(self):
        workflow = (ROOT / '.github/workflows/ci.yml').read_text()
        self.assertIn('run: python3 -m unittest discover -s tests', workflow)
        self.assertIn('run: mypy --strict bench/seeds.py bench/core.py bench/client.py', workflow)
