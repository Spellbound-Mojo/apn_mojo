"""Exercise catalog generation independently of the Mojo compiler."""

import json
import unittest

from catalog import REAL, REAL_COMPLEX, Function, Unary, contracts, unary_contracts, additional_contracts
import declarations
import scalars
from stage import ROOT
import unary


class CatalogTests(unittest.TestCase):
    def test_scalar_signatures_match_the_public_inventory(self):
        exports = json.loads((ROOT / "docs/public-exports.json").read_text())["exports"]
        for name, op in unary_contracts().items():
            public = exports[f"apn_mojo.{name}"]["overloads"]
            actual = [unary.scalar(op, family)[0] for family in op.families]
            self.assertCountEqual(actual, [unary.normalized(item["signature"]) for item in public])

    def test_all_catalog_declarations_match_the_inventory(self):
        exports = json.loads((ROOT / "docs/public-exports.json").read_text())["exports"]
        self.assertEqual(len({op.name for op in contracts()}), 68)
        for sparse in (False, True):
            rendered, names = declarations.additions(exports, sparse)
            self.assertEqual(set(names), {op.name for op in contracts()})
            self.assertEqual(rendered.count("def "), 77)
        source = (ROOT / "src/apn_mojo/common/functions.mojo").read_text()
        scalars.rewrite(source, exports)
        with self.assertRaisesRegex(ValueError, "scalar target"):
            scalars.rewrite(source.replace("return _float_beta(", "return _float_betaln(", 1), exports)

    def test_controls_are_not_mapped(self):
        ops = list(declarations.overloads())
        for name, key in (("comb", "repetition"), ("lambertw", "k"), ("rootn", "n")):
            record, = [r for r in ops if r.op.name == name]
            self.assertNotIn(key, record.op.names)
            self.assertIn(key + ":", record.forward(True))
        self.assertEqual([len(r.axes) for r in ops if r.op.name == "zeta"], [1, 2])

    def test_unsupported_policies_and_ambiguous_arguments(self):
        valid = Function("foo", ("a", "b"), "real")
        for rows in ([valid, valid], [Function("bad", ("x",), "unknown")],
                     [Function("bad", ("x", "x"), "power")], [Function("foo", ("v",), "comb")]):
            with self.assertRaises(ValueError):
                list(additional_contracts(rows))

    def test_pair_generation_needs_only_the_scalar_contract(self):
        op = Unary("example", REAL, ("first", "second"))
        header, body = unary.scalar(op, REAL[0])
        self.assertIn("raises -> Tuple[Float, Float]", header)
        self.assertEqual(body, "return _float_example(value, context=context)")
        self.assertIn("Tuple[_UnaryResult[V], _UnaryResult[V]]", unary.signature(op))
        self.assertEqual(unary.call(op), "return _real_unary_pair[_float_example, _ball_example](values, context)")

    def test_invalid_records_are_rejected(self):
        sin = Unary("sin", REAL_COMPLEX)
        for records in (
            [sin, sin], [Unary("bad name", REAL)], [Unary("empty", ())],
            [Unary("none", REAL, ())], [Unary("bad", REAL, ("x", "x"))],
            [Unary("triple", REAL, ("a", "b", "c"))], [Unary("pair", REAL_COMPLEX, ("x", "y"))],
        ):
            with self.subTest(records=records), self.assertRaises(ValueError):
                unary_contracts(records)

    def test_missing_or_changed_adapters_are_rejected(self):
        ops = unary_contracts()
        scalar = (ROOT / "src/apn_mojo/common/functions.mojo").read_text()
        batch = (ROOT / "src/apn_mojo/batch/functions.mojo").read_text()
        for source, before, after, is_batch in (
            (scalar, "def sin_cos(value: Ball", "def renamed(value: Ball", False),
            (scalar, "return _float_sin(value,", "return _float_cos(value,", False),
            (batch, "_real_unary_pair[_float_sici,", "_real_unary_pair[_float_shichi,", True),
        ):
            with self.subTest(before=before), self.assertRaises(ValueError):
                unary.rewrite(source.replace(before, after, 1), ops, batch=is_batch)


if __name__ == "__main__":
    unittest.main()
