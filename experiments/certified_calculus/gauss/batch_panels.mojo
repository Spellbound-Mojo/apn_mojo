"""Time complete scalar and mapped Gauss solves on the same tree."""

from std.sys import argv
from apn_mojo import BallContext, ComplexBall, Rational, set_num_threads
from measure import Callback, Job, Method, Outcome, _measure, _time_case
from node_profile import _erf
from panels import _trial
from probe import _exponential
from rule import Certificate, RangeAdaptive, Selection
from worker import _exp_limit


def _erf_limit(z: ComplexBall, /, *, context: BallContext) raises -> Optional[Rational]:
    # erf(z) = 2 z / sqrt(pi) * integral_0^1 exp(-s^2 z^2) ds.
    # |z| <= 5 and |Im z| <= 2 imply |erf(z)| <= 10 e^4 < 1024.
    var y = z.imag().magnitude_upper().to_rational_exact()
    if y > 2 or z.real().magnitude_upper().to_rational_exact() + y > 5:
        return None
    return Rational(1024)


@no_inline
def _solve[f: Callback, certify: Certificate, mapped: Bool](job: Job) raises -> Outcome:
    var rule = RangeAdaptive[f, certify, mapped](
        job.goal, keep_wider=True, patience=2, selection=.guarded, delay_grid=True,
    )
    return _trial(rule, job.lo, job.hi, job.goal, job.budget, True)


def _compare[f: Callback, certify: Certificate](job: Job, target: Int, mapped: Bool) raises:
    if mapped:
        _time_case[_solve[f, certify, True]](job, target)
    else:
        _time_case[_solve[f, certify, False]](job, target)


def main() raises:
    var args = argv()
    if len(args) != 6:
        raise Error("Pass integrand, method, goal, budget and timing target.")
    var job = Job(Method.gauss, 0, 1, Int(args[3]), Int(args[4]))
    var target = Int(args[5])
    if args[2] == "simpson" and args[1] == "exp":
        _measure[_exponential, _exponential, False](job, target)
        return
    var mapped = args[2] == "mapped"
    if not mapped and args[2] != "scalar":
        raise Error("Choose scalar or mapped.")
    set_num_threads(4)
    if args[1] == "exp":
        _compare[_exponential, _exp_limit](job, target, mapped)
    elif args[1] == "erf":
        _compare[_erf, _erf_limit](job, target, mapped)
    else:
        raise Error("Choose exp or erf.")
