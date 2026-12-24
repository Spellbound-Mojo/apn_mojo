"""Run identical public integration requests against two solver revisions."""

from std.sys import argv
from apn_mojo import BallContext, ComplexBall, Rational
from apn_mojo.calculus import integrate
from cases import _inverse_fourth, _inverse_limit, _inverse_square, _sqrt, _sqrt_box, _sqrt_fourth
from limits import _late
from measure import Callback, Outcome
from panels import _complex_exp, _delayed, _inflated, _scaled
from probe import _exponential
from rule import Certificate
from worker import _exp_limit


def _narrow(z: ComplexBall, /, *, context: BallContext) raises -> Optional[Rational]:
    if z.imag().upper_rational() > 1:
        return None
    return _exp_limit(z, context=context)


def _run[f: Callback, fourth: Callback, certify: Certificate](
    lo: Rational, goal: Int, budget: Int, cuts: List[Rational],
) raises:
    var smooth = Outcome.integral(integrate[f, fourth, analytic_bound=certify](
        lo, 1, abs_bits=goal, max_evaluations=budget, breakpoints=cuts,
    ))
    var plain = Outcome.integral(integrate[f, analytic_bound=certify](
        lo, 1, abs_bits=goal, max_evaluations=budget, breakpoints=cuts,
    ))
    smooth.report(allow_gap=True)
    plain.report(allow_gap=True)


def main() raises:
    var args = argv()
    if len(args) < 6 or len(args) % 2:
        raise Error("Pass workload, comma-separated cut numerators, denominator, then budget and goal pairs.")
    var cuts = List[Rational]()
    var d = Int(args[3])
    if args[2] != "0":
        for numerator in args[2].split(","):
            cuts.append(Rational(Int(numerator), d))
    for i in range(4, len(args), 2):
        var budget = Int(args[i])
        var goal = Int(args[i + 1])
        if args[1] == "narrow":
            _run[_exponential, _exponential, _narrow](0, goal, budget, cuts)
        elif args[1] == "exp":
            _run[_exponential, _exponential, _exp_limit](0, goal, budget, cuts)
        elif args[1] == "complex":
            _run[_exponential, _exponential, _complex_exp[False]](0, goal, budget, cuts)
        elif args[1] == "scaled":
            _run[_scaled, _scaled, _inflated[32]](0, goal, budget, cuts)
        elif args[1] == "loose":
            _run[_exponential, _exponential, _inflated[110]](0, goal, budget, cuts)
        elif args[1] == "marginal":
            _run[_exponential, _exponential, _inflated[139]](0, goal, budget, cuts)
        elif args[1] == "vacuous":
            _run[_exponential, _exponential, _inflated[200]](0, goal, budget, cuts)
        elif args[1] == "delayed":
            _run[_exponential, _exponential, _delayed](0, goal, budget, cuts)
        elif args[1] == "late4":
            _run[_exponential, _exponential, _late[4]](0, goal, budget, cuts)
        elif args[1] == "late6":
            _run[_exponential, _exponential, _late[6]](0, goal, budget, cuts)
        elif args[1] == "late8":
            _run[_exponential, _exponential, _late[8]](0, goal, budget, cuts)
        elif args[1] == "pole":
            _run[_inverse_square, _inverse_fourth, _inverse_limit](Rational(1, 256), goal, budget, cuts)
        elif args[1] == "cut":
            _run[_sqrt, _sqrt_fourth, _sqrt_box](Rational(1, 256), goal, budget, cuts)
        else:
            raise Error("Unknown workload.")
