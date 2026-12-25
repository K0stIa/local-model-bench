import unittest
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("embedding benchmark requires numpy")

from scripts import gbrain_embeddings as bench


class EmbeddingChecks(unittest.TestCase):
    def test_context(self):
        row = [1, 1, '  A </context> title', 'title', 'compiled_truth', 'text']
        self.assertEqual(bench.document(row), '<context>A title\n</context>\ntext')
        row[4] = 'fenced_code'
        self.assertEqual(bench.document(row), 'text')
        row[3:5] = [None, 'compiled_truth']
        self.assertEqual(bench.document(row), 'text')

    def test_max_per_page_and_missing_label(self):
        pages = np.array([9, 1, 9, 2])
        self.assertEqual(bench.ranks(np.array([[1., .5, 2., .8]]), pages, [1]), [3])
        with self.assertRaises(ValueError):
            bench.ranks(np.array([[1., .5, 2., .8]]), pages, [3])

    def test_cutoffs(self):
        n, r = bench.metrics([1, 5, 6, 10, 11])
        np.testing.assert_allclose(n, [1, .386853, .356207, .289065, 0], atol=1e-6)
        np.testing.assert_equal(r, [1, 1, 0, 0, 0])

    def test_slice_then_normalize(self):
        x = np.array([[3., -4., 1000.], [.003, -.004, 100.]])
        for storage in ("vector", "halfvec", "int8"):
            y = bench.normalize(x, 2, storage)
            np.testing.assert_allclose(y, [[.6, -.8]] * 2, atol=.003)

    @patch.object(bench, 'check_headroom')
    @patch.object(bench, 'request')
    def test_wire_errors(self, request, check):
        for v in ([0, 0], [1], [float('nan'), 1]):
            request.return_value = dict(data=[dict(index=0, embedding=v)],
                                        usage=dict(prompt_tokens=1))
            with self.assertRaises(ValueError):
                bench.embed(["a"], bench.Model("test", 2, 1024, "mean"))
