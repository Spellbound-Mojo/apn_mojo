"""Report exact witnesses and probe counts for a generated table."""

from std.sys import argv
from apn_mojo import Rational
from apn_mojo.calculus.integration import _integrate
from cases import _inverse_fourth, _inverse_limit, _inverse_square, _sqrt, _sqrt_box, _sqrt_fourth
from measure import Callback, Outcome
from probe import _exponential
from rule import Adaptive, Certificate, RangeAdaptive
from worker import _exp_limit
import _gauss_table as table


def _compare[f: Callback, d: Callback, certify: Certificate](
    lo: Rational, goal: Int, budget: Int,
) raises:
    var smooth = Adaptive[f, d, certify](goal)
    var plain = RangeAdaptive[f, certify](goal)
    var a = _integrate(smooth, lo, 1, goal, budget, None)
    var b = _integrate(plain, lo, 1, goal, budget, None)
    print(table.last, table.bits, goal, smooth.attempts, smooth.accepted, plain.attempts, plain.accepted)
    Outcome.integral(a^).report()
    Outcome.integral(b^).report()


def main() raises:
    var args = argv()
    if len(args) < 4:
        raise Error("Pass integrand, budget and one or more goals.")
    var budget = Int(args[2])
    for i in range(3, len(args)):
        var goal = Int(args[i])
        if args[1] == "exp":
            _compare[_exponential, _exponential, _exp_limit](0, goal, budget)
        elif args[1] == "pole":
            _compare[_inverse_square, _inverse_fourth, _inverse_limit](Rational(1, 256), goal, budget)
        elif args[1] == "cut":
            _compare[_sqrt, _sqrt_fourth, _sqrt_box](Rational(1, 256), goal, budget)
        else:
            raise Error("Unknown workload.")
