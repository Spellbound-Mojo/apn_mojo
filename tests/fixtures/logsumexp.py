"""Generate rational bounds for logsumexp with python-flint in the comparison environment."""

from fractions import Fraction as Q
from pathlib import Path

from flint import arb, ctx


near = -Q("1.09861228866810969139524523692252570464749055782274945173469433363749")
offset = Q(2**250, 3)
cases = [
    [0, 0, 0, 0, 0],
    [Q(1, 3), Q(1, 5), -Q(1, 3), 1],
    [-1001, -1000, -1002],
    [10000, 9999, 9998, 9997],
    [0, -1000, -1001],
    [1, -37, -64, -128],
    [Q(5, 4), -1000, -1000],
    [near, near, near],
    [near, near, near - Q(1, 2**210)],
    [offset, offset + 1, offset - Q(1, 7)],
    [-offset, -offset, -offset - 1],
    [Q(1, 2**180), 0, -Q(1, 2**180)],
]


def rows(inputs):
    for values in inputs:
        ctx.prec = 2304
        total = sum((arb(x.numerator) / x.denominator).exp() for x in values)
        # The positive correction above the midpoint 5/4 is about 2**-1444.
        # Both reference bounds must stay strictly above that midpoint.
        ctx.prec = 1792 if max(values) == Q(5, 4) else 448
        result = total.log()
        bounds = []
        for end in (result.lower(), result.upper()):
            m, e = end.man_exp()
            bounds.append(Q(int(m)) * Q(2)**int(e))
        yield " ".join(map(str, [*bounds, *values]))


if __name__ == "__main__":
    Path(__file__).with_suffix(".txt").write_text("\n".join(rows(cases)) + "\n")
