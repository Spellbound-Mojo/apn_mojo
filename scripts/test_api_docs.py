"""Regression tests for the source signatures used in the API reference."""

import unittest

from api_docs import parse_signature
from api_reference import display_signature


class SignatureTests(unittest.TestCase):
    def test_keyword_only_callback(self):
        for inputs in ("f: _Evaluator", "f: _Evaluator, fourth: _Evaluator"):
            sig = (f"def integrate[{inputs}, *, analytic_bound: _AnalyticBound]"
                   "(a: Rational, *, abs_bits: Int) raises -> IntegralResult")
            parsed = parse_signature(sig)
            names = ["f", "fourth"] if "fourth" in inputs else ["f"]
            self.assertEqual([p["name"] for p in parsed["parameters"]], names + ["analytic_bound"])
            self.assertFalse(any(p["variadic"] for p in parsed["parameters"]))
            self.assertEqual([a["name"] for a in parsed["arguments"]], ["a", "abs_bits"])
            self.assertIn("*, analytic_bound", " ".join(display_signature(sig).split()))

    def test_variadic_and_inferred_parameters_survive(self):
        params = parse_signature("def collect[T: AnyType, //, *items: T](x: T)")["parameters"]
        self.assertEqual([(p["name"], p["inferred"], p["variadic"]) for p in params],
                         [("T", True, False), ("items", False, True)])


if __name__ == "__main__":
    unittest.main()
