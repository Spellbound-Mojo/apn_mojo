"""Run identical public integration requests against two solver revisions."""

from std.sys import argv
from apn_mojo import Ball, BallContext, ComplexBall, Rational, ball
from apn_mojo.calculus import integrate
from cases import _inverse_fourth, _inverse_limit, _inverse_square, _sqrt, _sqrt_box, _sqrt_fourth
from limits import _late
from measure import Callback, Job, Method, Outcome, _time_solve
from panels import _complex_exp, _delayed, _inflated, _scaled
from probe import _exponential
from rule import Certificate
from worker import _exp_limit


def _narrow(z: ComplexBall, /, *, context: BallContext) raises -> Optional[Rational]:
    if z.imag().upper_rational() > 1:
        return None
    return _exp_limit(z, context=context)


def _reflected[f: Callback](x: Ball, /, *, context: BallContext) raises -> Ball:
    # Reflection about the midpoint of [1/256, 1] preserves the integral
    # and has positive sign in the fourth derivative.
    return f(ball.subtract(Rational(257, 256), x, context=context), context=context)


def _reflected_limit(z: ComplexBall, /, *, context: BallContext) raises -> Optional[Rational]:
    var distance = Rational(257, 256) - z.real().upper_rational()
    if distance <= 0:
        return None
    return Rational(1) / (distance ** 2)


comptime Trial = Tuple[Job, List[Rational]]


@no_inline
def _solve[f: Callback, fourth: Callback, certify: Certificate](trial: Trial) raises -> Outcome:
    ref j = trial[0]
    if j.method == Method.simpson:
        return Outcome.integral(integrate[f, fourth, analytic_bound=certify](
            j.lo, j.hi, abs_bits=j.goal, max_evaluations=j.budget, breakpoints=trial[1],
        ))
    return Outcome.integral(integrate[f, analytic_bound=certify](
        j.lo, j.hi, abs_bits=j.goal, max_evaluations=j.budget, breakpoints=trial[1],
    ))


def _run[f: Callback, fourth: Callback, certify: Certificate](
    lo: Rational, goal: Int, budget: Int, cuts: List[Rational], method: Method, target: Int,
) raises:
    var job = Job(method, lo, 1, goal, budget)
    var trial = Trial(job, cuts.copy())
    if target:
        job.goal = 4
        _time_solve[Trial, _solve[f, fourth, certify]]((job, cuts.copy()), trial, target)
        return
    _solve[f, fourth, certify](trial).report(allow_gap=True)
    trial[0].method = Method.ranges
    _solve[f, fourth, certify](trial).report(allow_gap=True)


def main() raises:
    var args = argv()
    if len(args) < 6 or len(args) % 2:
        raise Error("Pass workload, comma-separated cut numerators, denominator, then budget and goal pairs.")
    var timing = args[2] == "simpson" or args[2] == "range"
    var method = Method.simpson if args[2] != "range" else Method.ranges
    var target = 0
    if timing:
        target = Int(args[5])
        if target <= 0 or len(args) > 8:
            raise Error("Pass method, goal, budget, positive sample time and optional cut data.")
    var cuts = List[Rational]()
    var index = 6 if timing else 2
    if len(args) > index and args[index] != "0":
        var d = Int(args[index + 1])
        for numerator in args[index].split(","):
            cuts.append(Rational(Int(numerator), d))
    for i in range(4, 6 if timing else len(args), 2):
        var budget = Int(args[i])
        var goal = Int(args[3] if timing else args[i + 1])
        if args[1] == "narrow":
            _run[_exponential, _exponential, _narrow](0, goal, budget, cuts, method, target)
        elif args[1] == "exp":
            _run[_exponential, _exponential, _exp_limit](0, goal, budget, cuts, method, target)
        elif args[1] == "complex":
            _run[_exponential, _exponential, _complex_exp[False]](0, goal, budget, cuts, method, target)
        elif args[1] == "scaled":
            _run[_scaled, _scaled, _inflated[32]](0, goal, budget, cuts, method, target)
        elif args[1] == "loose":
            _run[_exponential, _exponential, _inflated[110]](0, goal, budget, cuts, method, target)
        elif args[1] == "marginal":
            _run[_exponential, _exponential, _inflated[139]](0, goal, budget, cuts, method, target)
        elif args[1] == "vacuous":
            _run[_exponential, _exponential, _inflated[200]](0, goal, budget, cuts, method, target)
        elif args[1] == "delayed":
            _run[_exponential, _exponential, _delayed](0, goal, budget, cuts, method, target)
        elif args[1] == "late4":
            _run[_exponential, _exponential, _late[4]](0, goal, budget, cuts, method, target)
        elif args[1] == "late6":
            _run[_exponential, _exponential, _late[6]](0, goal, budget, cuts, method, target)
        elif args[1] == "late8":
            _run[_exponential, _exponential, _late[8]](0, goal, budget, cuts, method, target)
        elif args[1] == "pole":
            _run[_inverse_square, _inverse_fourth, _inverse_limit](Rational(1, 256), goal, budget, cuts, method, target)
        elif args[1] == "reflected":
            _run[_reflected[_inverse_square], _reflected[_inverse_fourth], _reflected_limit](
                Rational(1, 256), goal, budget, cuts, method, target,
            )
        elif args[1] == "cut":
            _run[_sqrt, _sqrt_fourth, _sqrt_box](Rational(1, 256), goal, budget, cuts, method, target)
        else:
            raise Error("Unknown workload.")
