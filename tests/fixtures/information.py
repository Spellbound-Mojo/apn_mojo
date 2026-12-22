"""Generate independent bounds with the comparison environment's python-flint.

Each row gives the function, two rational inputs (the second is unused for
unary calls) and exact lower and upper bounds. The Mojo test requires both
bounds to round identically in every tested format and rounding mode.
"""

from fractions import Fraction as Q
from pathlib import Path

from flint import arb, ctx

tiny = Q(1, 2**160)
third = Q(1, 3)
cases = {
    "softplus": (lambda x, y: (1 + x.exp()).log(), [-1000, -third, 0, 17]),
    "expit": (lambda x, y: 1 / (1 + (-x).exp()), [-1000, -third, tiny, 37]),
    "log_expit": (lambda x, y: (1 / (1 + (-x).exp())).log(), [-20, third, 1000]),
    "logit": (lambda x, y: (x / (1 - x)).log(), [tiny, third, Q(1, 2) + tiny, 1 - tiny]),
    "logaddexp": (lambda x, y: (x.exp() + y.exp()).log(),
                  [(-1001, -1000), (-third, -third), (1000, 999), (2, -37)]),
    "xlogy": (lambda x, y: x * y.log(), [(-2, third), (third, 1 + tiny), (5, tiny)]),
    "xlog1py": (lambda x, y: x * (1 + y).log(), [(5, -third), (-third, tiny), (2, tiny - 1)]),
    "entr": (lambda x, y: -x * x.log(), [tiny, third, 1 + tiny, 13]),
    "rel_entr": (lambda x, y: x * (x / y).log(),
                 [(third, 2), (1 - tiny, 1), (1, 1 - tiny), (1, tiny)]),
    "kl_div": (lambda x, y: x * (x / y).log() - x + y,
               [(third, 2), (1 - tiny, 1), (1, 1 - tiny), (1, tiny), (1 + third, 1),
                (3 + Q(1, 2**14), 3), (3 - Q(1, 2**14), 3)]),
}


def rational(bound):
    m, e = bound.man_exp()
    return Q(int(m)) * Q(2)**int(e)


def real(x):
    return arb(x.numerator) / x.denominator


def rows():
    for name, (formula, inputs) in cases.items():
        for item in inputs:
            x, y = item if isinstance(item, tuple) else (item, 0)
            ctx.prec = 2304
            value = formula(real(x), real(y))
            ctx.prec = 512
            enclosure = value + 0
            yield f"{name} {x} {y} {rational(enclosure.lower())} {rational(enclosure.upper())}"


if __name__ == "__main__":
    Path(__file__).with_suffix(".txt").write_text("\n".join(rows()) + "\n")
