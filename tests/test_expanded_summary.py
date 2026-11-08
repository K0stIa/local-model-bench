import importlib.util
import pathlib
import unittest

path = pathlib.Path(__file__).resolve().parents[1] / 'scripts' / 'summarize_expanded.py'
spec = importlib.util.spec_from_file_location('expanded_summary', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

class CoverageTests(unittest.TestCase):
    def test_complete_resumed_parts_are_order_independent(self):
        module.validate_coverage([{'task': 'b'}, {'task': 'a'}], ['a', 'b'])

    def test_duplicate_rejected(self):
        with self.assertRaises(ValueError):
            module.validate_coverage([{'task': 'a'}, {'task': 'a'}], ['a', 'b'])

    def test_missing_rejected(self):
        with self.assertRaises(ValueError):
            module.validate_coverage([{'task': 'a'}], ['a', 'b'])

    def test_transport_error_rejected(self):
        with self.assertRaises(ValueError):
            module.validate_coverage([{'task': 'a', 'error': 'interrupted'}], ['a'])
