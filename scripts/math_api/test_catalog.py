"""Exercise catalog generation independently of the Mojo compiler."""

from collections import defaultdict
from contextlib import redirect_stdout
import io
import json
import re
import unittest

from catalog import REAL, REAL_COMPLEX, Control, Function, Unary, contracts, unary_contracts, additional_contracts
import declarations
import scalars
from generate import DRAFT, ROOT, PACKAGE, bindings, regenerate, reexports


class CatalogTests(unittest.TestCase):
    def test_generated_signatures_match_the_public_inventory(self):
        exports = json.loads((ROOT / "docs/public-exports.json").read_text())["exports"]
        for module, package in (("common", "apn_mojo"), ("batch", "batch")):
            expected = defaultdict(list)
            for header, _ in bindings(module):
                name = re.match(r"def (\w+)", header)[1]
                expected[name].append(header)
            self.assertEqual(set(expected), {op.name for op in contracts()})
            for name, signatures in expected.items():
                entries = exports[f"{package}.{name}"]["overloads"]
                self.assertEqual(signatures, [item["signature"] for item in entries])

    def test_sparse_coverage(self):
        unary = (ROOT / "tests/test_sparse_unified.mojo").read_text()
        cases = set(re.findall(r"_(?:check|pair)\(math\.(\w+)\(", unary))
        self.assertEqual(cases, set(unary_contracts()))
        operands = (ROOT / "tests/test_sparse_operands.mojo").read_text()
        covered = set(re.findall(r"\bmath\.(\w+)\(", operands))
        self.assertFalse({op.name for op in additional_contracts()} - covered)

    def test_controls_are_not_mapped(self):
        ops = list(declarations.overloads())
        for name, key in (("comb", "repetition"), ("lambertw", "k"), ("rootn", "n")):
            record, = [r for r in ops if r.op.name == name]
            self.assertNotIn(key, record.op.operands)
            self.assertIn(key + ":", record.header(root=True))
        self.assertEqual([len(r.axes) for r in ops if r.op.name == "zeta"], [1, 2])

    def test_control_forwarding_across_bindings(self):
        for name, declaration, argument, scalar in (
            ("rootn", "n: Int", "value, n, context=context", "_float_rootn(value, n, context=context)"),
            ("lambertw", "k: Int = 0", "value, k=k, context=context", "_float_lambertw(value, k=k, context=context)"),
            ("comb", "repetition: Bool = False", "N, k, repetition=repetition",
             "_comb_repeated(N, k) if repetition else _integer_comb(N, k)"),
        ):
            with self.subTest(name=name):
                record, = (r for r in declarations.overloads() if r.op.name == name)
                for header in (record.header(), record.header(root=True)):
                    self.assertIn(declaration, header)
                self.assertIn(argument, record.forward())
                self.assertIn(argument, declarations.lifted_body(record))
                header, call = next(scalars.adapters(record.op))
                self.assertIn(declaration, header)
                self.assertEqual(call, "return " + scalar)

    def test_invalid_controls_are_rejected(self):
        for controls in ((Control("x", "Int"),), (Control("context", "Int"),),
                         (Control("k", "Int", "0", "_other"),)):
            with self.assertRaises(ValueError):
                list(additional_contracts([Function("bad", ("x",), "branch", controls)]))

    def test_unsupported_policies_and_ambiguous_arguments(self):
        valid = Function("foo", ("a", "b"), "real")
        for rows in ([valid, valid], [Function("bad", ("x",), "unknown")],
                     [Function("bad", ("x", "x"), "power")], [Function("foo", ("v",), "comb")]):
            with self.assertRaises(ValueError):
                list(additional_contracts(rows))

    def test_pair_generation_needs_only_the_scalar_contract(self):
        op = Unary("example", REAL, ("first", "second"))
        header, body = next(scalars.adapters(op))
        record, = declarations.lift(op)
        self.assertIn("raises -> Tuple[Float, Float]", header)
        self.assertEqual(body, "return _float_example(value, context=context)")
        self.assertIn("Tuple[_Stored[V, _Mapped[V.Element]], _Stored[V, _Mapped[V.Element]]]", record.header())
        self.assertEqual(declarations.selector(record), "return _real_unary_pair[_float_example, _ball_example](value, context)")

    def test_invalid_records_are_rejected(self):
        sin = Unary("sin", REAL_COMPLEX)
        for records in (
            [sin, sin], [Unary("bad name", REAL)], [Unary("empty", ())],
            [Unary("none", REAL, ())], [Unary("bad", REAL, ("x", "x"))],
            [Unary("triple", REAL, ("a", "b", "c"))], [Unary("pair", REAL_COMPLEX, ("x", "y"))],
        ):
            with self.subTest(records=records), self.assertRaises(ValueError):
                unary_contracts(records)

    def test_regeneration_preserves_source_docs_and_repairs_call_drift(self):
        for module, before, after in (
            ("common", "return _float_sin(value,", "return _float_cos(value,"),
            ("batch", "_bound4[type_of(plan).Row,", "_bound3[type_of(plan).Row,"),
            ("batch", "_real_unary_pair[_float_sici,", "_real_unary_pair[_float_shichi,"),
            ("common", "return _batch_sin(value,", "return _batch_cos(value,"),
        ):
            with self.subTest(module=module, before=before):
                source = (PACKAGE / module / "functions.mojo").read_text()
                changed = source.replace(before, after, 1)
                self.assertNotEqual(source, changed)
                self.assertEqual(regenerate(module, changed), source)

    def test_export_blocks_follow_the_catalog(self):
        for module, directory in (("common", PACKAGE), ("batch", PACKAGE / "batch")):
            source = (directory / "__init__.mojo").read_text()
            changed = source.replace("    sin,\n", "")
            self.assertNotEqual(source, changed)
            self.assertEqual(reexports(module, changed), source)

    def test_new_signatures_get_drafts_that_must_be_documented(self):
        source = (PACKAGE / "common/functions.mojo").read_text()
        changed = source.replace("def sin(value: Ball", "def renamed(value: Ball", 1)
        with redirect_stdout(io.StringIO()):
            restored = regenerate("common", changed, drafts=True)
        self.assertIn("def sin(value: Ball", restored)
        self.assertEqual(restored.count(DRAFT), 1)
        with self.assertRaisesRegex(ValueError, "docstring for def sin"):
            regenerate("common", restored)

    def test_missing_documentation_is_rejected(self):
        source = (PACKAGE / "common/functions.mojo").read_text()
        with self.assertRaisesRegex(ValueError, "docstring for def sin"):
            regenerate("common", source.replace("def sin(value: Ball", "def renamed(value: Ball", 1))


if __name__ == "__main__":
    unittest.main()
