import unittest
from bench.suites import load_suite, grade

class HumanEvalPlusTests(unittest.TestCase):
    def test_full_dataset(self):
        tasks = load_suite('humanevalplus')
        self.assertEqual(len(tasks), 164)
        self.assertEqual({t['id'] for t in tasks}, {'HumanEval/'+str(i) for i in range(164)})
        self.assertTrue(all(t['kind'] == 'humanevalplus' for t in tasks))
        self.assertEqual(sum(len(t['source']['base_input'])+len(t['source']['plus_input']) for t in tasks),124253)

    def test_reference_and_wrong(self):
        task = load_suite('humanevalplus')[0]
        row = task['source']
        self.assertEqual(grade(task, {'content': row['prompt']+row['canonical_solution']})['status'], 'pass')
        self.assertEqual(grade(task, {'content': 'def has_close_elements(numbers, threshold): return False'})['status'],
                         'wrong_answer')

    def test_sandbox_numpy(self):
        from bench.sandbox import execute
        self.assertTrue(execute('import numpy as np; assert np.allclose([1.0], [1.0])')['passed'])

class PlusRegressionTests(unittest.TestCase):
    def test_find_zero_oracle_uses_polynomial_residual(self):
        task = load_suite('humanevalplus')[32]
        # Test only simple valid polynomials to isolate the special oracle semantics.
        task['source'] = dict(task['source'], base_input=[[[1, 2]], [[-6, 11, -6, 1]]], plus_input=[])
        code = '''def find_zero(xs):
    def poly(x):
        result=0
        for c in reversed(xs): result=result*x+c
        return result
    lo,hi=-1.,1.
    while poly(lo)*poly(hi)>0: lo*=2;hi*=2
    for _ in range(200):
        mid=(lo+hi)/2
        if poly(mid)==0: return mid
        if poly(lo)*poly(mid)<=0: hi=mid
        else: lo=mid
    return (lo+hi)/2
'''
        self.assertTrue(grade(task, {'content':code})['functional_pass'])

    def test_full_reference_with_longer_cpu_budget(self):
        task = load_suite('humanevalplus')[139]
        row = task['source']
        self.assertTrue(grade(task, {'content':row['prompt']+row['canonical_solution']})['functional_pass'])

    def test_cpu_limit_rejects_unbounded_values(self):
        from bench.sandbox import execute
        for value in (0, -1, 61, 1.5, True):
            with self.assertRaises(ValueError): execute('assert True', cpu_seconds=value)

class FullMemoryRegressionTests(unittest.TestCase):
    def test_extreme_tribonacci_reference(self):
        task=load_suite('humanevalplus')[130]
        row=task['source']
        self.assertTrue(grade(task, {'content':row['prompt']+row['canonical_solution']})['functional_pass'])
