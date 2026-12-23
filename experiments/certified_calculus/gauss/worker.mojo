"""Measure the explicit analytic contract and the full single-panel solve."""

from std.sys import argv
from apn_mojo import Ball, BallContext, ComplexBall, Rational, ball
from probe import _exponential, _fifth, _fourth_of_fifth
from measure import Callback, Job, Method, Outcome, _decay, _decay_fourth, _measure, _time_case
from rule import Certificate, attempt


def _exp_limit(z: ComplexBall, /, *, context: BallContext) raises -> Optional[Rational]:
    # exp is entire and its complex modulus depends only on the real part.
    var y = ball.exp(Ball(z.real().upper_rational(), precision=context.precision()), context=context)
    if not y.is_finite():
        return None
    return y.upper_rational()


def _decay_limit(z: ComplexBall, /, *, context: BallContext) raises -> Optional[Rational]:
    var y = _decay(Ball(z.real().lower_rational(), precision=context.precision()), context=context)
    if not y.is_finite():
        return None
    return y.upper_rational()


def _fifth_limit(z: ComplexBall, /, *, context: BallContext) raises -> Optional[Rational]:
    # The polynomial is entire. Bound the modulus by |Re z| + |Im z|.
    var x = z.real().magnitude_upper().to_rational_exact()
    var y = z.imag().magnitude_upper().to_rational_exact()
    return (x + y) ** 5


@no_inline
def _solve_gauss[f: Callback, d: Callback, certify: Certificate](job: Job) raises -> Outcome:
    var trial = attempt[f, d, certify](
        job.lo, job.hi, abs_bits=job.goal, max_evaluations=job.budget,
    )
    if trial.order == 0 or trial.result.evaluations() != trial.order + 1:
        raise Error("A timed Gauss solve must succeed without fallback.")
    return .integral(trial.result)


def _run[f: Callback, d: Callback, certify: Certificate](job: Job, target: Int) raises:
    if job.method == Method.simpson:
        _measure[f, d, False](job, target)
    else:
        _time_case[_solve_gauss[f, d, certify]](job, target)


def main() raises:
    var args = argv()
    if len(args) != 6 or (args[2] != "gauss" and args[2] != "simpson"):
        raise Error("Pass integrand, gauss or simpson, goal bits, budget and sample nanoseconds.")
    var method = Method.simpson if args[2] == "simpson" else Method.gauss
    var job = Job(method, 0, 1, Int(args[3]), Int(args[4]))
    var target = Int(args[5])
    if args[1] == "exp":
        _run[_exponential, _exponential, _exp_limit](job, target)
    elif args[1] == "fifth":
        _run[_fifth, _fourth_of_fifth, _fifth_limit](job, target)
    elif args[1] == "decay":
        _run[_decay, _decay_fourth, _decay_limit](job, target)
    else:
        raise Error("Unknown workload.")
