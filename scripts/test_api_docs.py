"""Regression tests for source signatures, docstring sections, and API rendering."""

import unittest

import markdown

from api_docs import parse_signature
from api_reference import build_symbol_index, display_signature, extract_examples, package_markdown, parse_description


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

    def test_parse_description_and_examples(self):
        raw = (
            "Compute the factorial.\n\n"
            "Limitations:\n"
            "    Negative inputs raise.\n\n"
            "Examples:\n"
            "    ```mojo\n"
            "    from apn_mojo import Integer, factorial\n"
            "    print(factorial(5))  # 120\n"
            "    ```\n"
        )
        body, sections = parse_description(raw)
        self.assertEqual(body, "Compute the factorial.")
        self.assertEqual(sections["Limitations"], "Negative inputs raise.")
        self.assertIn("factorial(5)", sections["Examples"])
        examples = extract_examples(raw)
        self.assertEqual(len(examples), 1)
        self.assertIn("print(factorial(5))  # 120", examples[0])

    def test_symbol_index_includes_types_methods_and_functions(self):
        api = dict(entries={
            "integer.Integer": dict(
                kind="struct",
                signature="struct Integer(Copyable)",
                summary="An exact signed integer.",
                description="Examples:\n```mojo\nvar n = Integer(42)\n```",
                methods=dict(
                    sign=[dict(
                        signature="def sign(self) -> Int",
                        summary="Return -1, 0, or 1.",
                        description="",
                        parameters=[], args=[], returns=dict(type="Int", doc="Sign."),
                        raises=False, error="", raises_doc="",
                    )]
                ),
            ),
            "integer.gcd": dict(
                kind="function",
                provider="integer/number_theory",
                overloads=[dict(
                    signature="def gcd(a: Integer, b: Integer) -> Integer",
                    summary="Greatest common divisor.",
                    description="Examples:\n```mojo\nprint(gcd(12, 18))\n```",
                    parameters=[], args=[], returns=dict(type="Integer", doc="GCD."),
                    raises=False, error="", raises_doc="",
                )],
            ),
        })
        index = build_symbol_index(api, {"integer": "reference/integer.md"})
        by_qual = {item["qualified"]: item for item in index}
        self.assertEqual(by_qual["integer.Integer"]["url"], "reference/integer/#Integer")
        self.assertTrue(by_qual["integer.Integer"]["hasExample"])
        self.assertEqual(by_qual["integer.Integer.sign"]["url"], "reference/integer/#Integer.sign")
        self.assertEqual(by_qual["integer.gcd"]["url"], "reference/integer/#gcd")
        self.assertTrue(by_qual["integer.gcd"]["hasExample"])

    def test_root_dispatcher_inherits_family_example(self):
        api = dict(entries={
            "apn_mojo.gamma": dict(
                kind="function",
                provider="common/functions",
                overloads=[dict(
                    signature="def gamma(value: _FloatArgument, *, context: Optional[ArithmeticContext] = None) raises -> Float",
                    summary="Euler's Gamma function.",
                    description="",
                    parameters=[], args=[], returns=dict(type="Float", doc="Gamma."),
                    raises=True, error="Error", raises_doc="On error.",
                )],
            ),
            "float.gamma": dict(
                kind="function",
                provider="float/special",
                overloads=[dict(
                    signature="def gamma(value: _FloatArgument, *, context: Optional[ArithmeticContext] = None) raises -> Float",
                    summary="Euler's Gamma function.",
                    description="Examples:\n```mojo\nprint(float.gamma(5))\n```",
                    parameters=[], args=[], returns=dict(type="Float", doc="Gamma."),
                    raises=True, error="Error", raises_doc="On error.",
                )],
            ),
        })
        index = build_symbol_index(api, {"apn_mojo": "reference/apn_mojo.md", "float": "reference/float.md"})
        by_qual = {item["qualified"]: item for item in index}
        self.assertTrue(by_qual["apn_mojo.gamma"]["hasExample"])

    def test_expandable_rows_render_arguments_returns_raises_html(self):
        api = dict(entries={
            "float.Float": dict(
                kind="struct",
                provider="float/value",
                signature="struct Float(Copyable)",
                summary="An arbitrary-precision floating-point number.",
                description="",
                traits=["Copyable"],
                fields=[],
                cases=[],
                aliases=[],
                parameters=[],
                methods=dict(
                    to_string=[dict(
                        signature="def to_string(self, base: Int = 10) raises -> String",
                        summary="Format the number.",
                        description=(
                            "Converts `self` in the given radix.\n\n"
                            "Limitations:\n    Base must be in 2..36.\n\n"
                            "Examples:\n    ```mojo\n    print(Float(1).to_string())  # => 1.0\n    ```\n"
                        ),
                        parameters=[],
                        args=[dict(name="base", type="Int", convention="read", variadic=False,
                                   description="Output radix.")],
                        returns=dict(type="String", doc="Formatted number."),
                        raises=True, error="Error", raises_doc="When `base` is out of range.",
                    )],
                ),
            ),
            "float.gamma": dict(
                kind="function",
                provider="float/special",
                overloads=[dict(
                    signature="def gamma(value: _FloatArgument) raises -> Float",
                    summary="Euler's Gamma function.",
                    description="Returns `gamma(value)` rounded once.",
                    parameters=[],
                    args=[dict(name="value", type="_FloatArgument", convention="read", variadic=False,
                               description="The operand.")],
                    returns=dict(type="Float", doc="Gamma of `value`."),
                    raises=True, error="Error", raises_doc="On invalid input.",
                )],
            ),
        })
        md_text = package_markdown(
            "float",
            api,
            page_of=lambda pkg, sym: f"../{pkg}/#{sym}",
            source_of=lambda provider: f"../../downloads/src/apn_mojo/{provider}.mojo",
        )
        rendered = markdown.Markdown(
            extensions=["admonition", "attr_list", "md_in_html", "def_list", "fenced_code", "tables", "codehilite"],
            extension_configs={"codehilite": {"guess_lang": False}},
        ).convert(md_text)

        for expected in (
            "<p><strong>Arguments</strong></p>",
            "<li><strong><code>base</code></strong> (<code>Int</code>): Output radix.</li>",
            "<li><strong><code>value</code></strong> (<code>FloatLike</code>): The operand.</li>",
            "<p><strong>Returns</strong></p>",
            "<p><code>String</code>: Formatted number.</p>",
            "<p><code>Float</code>: Gamma of <code>value</code>.</p>",
            "<p><strong>Raises</strong></p>",
            "<p><code>Error</code>: When <code>base</code> is out of range.</p>",
            "<p><code>Error</code>: On invalid input.</p>",
            '<p class="admonition-title">Limitations</p>',
            "<p><strong>Examples</strong></p>",
            '<a href="#Float.to_string">Permalink</a>',
            '<a href="#gamma">Permalink</a>',
        ):
            self.assertIn(expected, rendered)
        for forbidden in ("**Arguments**", "**Returns**", "**Raises**", "**Examples**", "[Permalink](#"):
            self.assertNotIn(forbidden, rendered)


if __name__ == "__main__":
    unittest.main()
