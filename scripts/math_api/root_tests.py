"""Exercise the root bindings and compare lifting against known scalar results."""

import re
from catalog import contracts
from generate import ROOT

OUT = ROOT / "build/unified"


# Independent of the dispatch generator. Each tuple gives the operation,
# family, mapped operands, controls and an independently known result.
CASES = (
    ("rootn", "Float", (27,), ("3",), "Float(3)"),
    ("comb", "Integer", (5, 2), (), "Integer(10)"),
    ("comb", "Integer", (5, 2), ("repetition=True",), "Integer(15)"),
    ("divide", "Integer", (7, 2), (), "Rational(7, 2)"),
    ("divide", "Integer", (7, 2), ("context=c",), 'Float("3.5", context=c)'),
    ("subtract", "Rational", (2, 5), (), "Rational(-3)"),
    ("subtract", "Complex", (2, 5), (), "Complex(-3)"),
    ("clip", "Integer", (7, 2, 4), (), "Integer(4)"),
    # With a = -1 the hypergeometric series terminates at 1 - b*x/c.
    ("hyp2f1", "Float", (-1, 2, 4, '"0.5"'), (), 'Float("0.75")'),
)


def known_results():
    yield "from std.testing import TestSuite, assert_true"
    yield "import apn_mojo as math"
    yield "from apn_mojo import ArithmeticContext, Batch, Complex, Float, FloatFormat, Integer, Rational, SparseBatch"
    yield ""
    yield "def test_known_results_in_every_operand_position() raises:"
    yield "    var c = ArithmeticContext(format=FloatFormat(53))"
    for name, family, values, controls, expected in CASES:
        operands = [f"{family}({v})" for v in values]

        def check(args, index):
            call = f"math.{name}({', '.join([*args, *controls])}){index}"
            return f"    assert_true({call}.same_representation({expected}))"

        yield check(operands, "")
        for i, value in enumerate(operands):
            for x in (f"Batch[{family}]([{value}])", f"SparseBatch[{family}](shape=[1], fill={value})"):
                args = operands.copy()
                args[i] = x
                yield check(args, "[0]")
    yield ""
    yield "def main() raises:"
    yield "    TestSuite.discover_tests[__functions_in_module()]().run()"


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "test_root_cases.mojo").write_text("\n".join(known_results()) + "\n")
    names = sorted({op.name for op in contracts()})
    pattern = re.compile(r"\bbatch\.(" + "|".join(names) + r")\(")
    seen = set()
    for suite in ("batch_math", "batch_promotions", "batch_functions"):
        test = (ROOT / f"tests/test_{suite}.mojo").read_text()
        seen.update(pattern.findall(test))
        rewritten, count = pattern.subn(r"unified.\1(", test)
        (OUT / f"test_root_{suite}.mojo").write_text(
            rewritten.replace("from std.testing", "import apn_mojo as unified\nfrom std.testing", 1)
        )
        print(suite, count, "root call sites")
    if seen != set(names):
        raise ValueError(f"Missing call sites for {sorted(set(names) - seen)}")
