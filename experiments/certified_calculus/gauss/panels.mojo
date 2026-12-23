"""Time the same real solve with no, single or per-panel certification."""

from std.sys import argv
from apn_mojo import Ball, BallContext, ComplexBall, Integer, Rational, ball, complex_ball
from apn_mojo.calculus._evaluation import _Work
from apn_mojo.calculus.integration import _PanelRule, _integrate, _refine
from probe import _exponential
from measure import Callback, Job, Method, Outcome, _measure, _time_case
from cases import _inverse_fourth, _inverse_limit, _inverse_square, _sqrt, _sqrt_box, _sqrt_fourth
from worker import _exp_limit
from rule import Adaptive, Certificate, RangeAdaptive, Selection, attempt
import _gauss_table as table


def _scaled(x: Ball, /, *, context: BallContext) raises -> Ball:
    return ball.multiply(4294967296, _exponential(x, context=context), context=context)


def _inflated[bits: Int](z: ComplexBall, /, *, context: BallContext) raises -> Optional[Rational]:
    var limit = _exp_limit(z, context=context)
    if not limit:
        return None
    return limit.value() * Rational(Integer(1) << bits)


def _trial[R: _PanelRule](
    mut rule: R, a: Rational, b: Rational, goal: Int, budget: Int, monitor: Bool,
) raises -> Outcome:
    if not monitor:
        return .integral(_integrate(rule, a, b, goal, budget, None))
    var work = _Work(goal, budget, None)
    var best = Ball.indeterminate()
    var result = _refine[R, True](rule, a, b, goal, work, best)
    if result:
        return .integral(result.value())
    return .plateau((best, work.calls, work.bits))


def _complex_exp[unit_only: Bool](
    z: ComplexBall, /, *, context: BallContext,
) raises -> Optional[Rational]:
    # Exercise a full complex enclosure in place of the real-part shortcut.
    var image = complex_ball.exp(z, context=context)
    if not image.is_finite():
        return None
    var magnitude = complex_ball.abs(image, context=context)
    if not magnitude.is_finite():
        return None
    var bound = magnitude.upper_rational()
    comptime if unit_only:
        # A deliberately restrictive prover. Every positive-width subpanel
        # of [0, 1] exceeds this bound somewhere, even after subdivision.
        if bound > 1:
            return None
    return bound


def _delayed(z: ComplexBall, /, *, context: BallContext) raises -> Optional[Rational]:
    # A prover restricted to a strip. The first two levels are too wide.
    if z.imag().upper_rational() > Rational(1, 4):
        return None
    return _complex_exp[False](z, context=context)


@no_inline
def _single[f: Callback, d: Callback, certify: Certificate](job: Job) raises -> Outcome:
    var trial = attempt[f, d, certify](
        job.lo, job.hi, abs_bits=job.goal, max_evaluations=job.budget,
    )
    return .integral(trial.result)


@no_inline
def _adaptive[f: Callback, d: Callback, certify: Certificate, backoff: Bool](job: Job) raises -> Outcome:
    var monitor = job.method == Method.monitor
    var rule = Adaptive[f, d, certify, backoff](
        job.goal, keep_wider=monitor or job.method == Method.retain, patience=2 if monitor else 0,
    )
    return _trial(rule, job.lo, job.hi, job.goal, job.budget, monitor)


@no_inline
def _gauss_range[f: Callback, certify: Certificate](job: Job) raises -> Outcome:
    var selection = Selection.fixed
    if job.method == Method.ellipse_range or job.method == Method.finest_range:
        selection = .first
    elif job.method == Method.cost_range:
        selection = .cost
    elif job.method == Method.tight_first_range:
        selection = .tight_first
    elif job.method == Method.tight_cost_range:
        selection = .tight_cost
    elif job.method == Method.guarded_range or job.method == Method.deferred_range:
        selection = .guarded
    var monitor = selection != Selection.fixed or job.method == Method.monitor_range
    var rule = RangeAdaptive[f, certify](
        job.goal, keep_wider=monitor or job.method == Method.retain_range, patience=2 if monitor else 0,
        selection=selection, delay_grid=job.method == Method.deferred_range,
    )
    if job.method == Method.finest_range:
        rule.cell_bits = table.max_bits
    return _trial(rule, job.lo, job.hi, job.goal, job.budget, monitor)


def _uses_range(method: Method) -> Bool:
    return (
        method == Method.gauss_range or method == Method.retain_range
        or method == Method.monitor_range or method == Method.ellipse_range or method == Method.finest_range
        or method == Method.cost_range or method == Method.tight_first_range or method == Method.tight_cost_range
        or method == Method.guarded_range or method == Method.deferred_range
    )


def _run[f: Callback, d: Callback, certify: Certificate](job: Job, target: Int) raises:
    if job.method == Method.simpson:
        _measure[f, d, False](job, target)
    elif job.method == Method.gauss:
        _time_case[_single[f, d, certify]](job, target)
    elif job.method == Method.eager:
        _time_case[_adaptive[f, d, certify, False]](job, target)
    elif _uses_range(job.method):
        _time_case[_gauss_range[f, certify]](job, target)
    else:
        _time_case[_adaptive[f, d, certify, True]](job, target)


def main() raises:
    var args = argv()
    if len(args) != 6:
        raise Error("Pass workload, method, goal bits, budget and sample nanoseconds.")
    var method = Method.simpson
    if args[2] == "single":
        method = .gauss
    elif args[2] == "adaptive":
        method = .adaptive
    elif args[2] == "eager":
        method = .eager
    elif args[2] == "gauss_range":
        method = .gauss_range
    elif args[2] == "retain":
        method = .retain
    elif args[2] == "retain_range":
        method = .retain_range
    elif args[2] == "monitor":
        method = .monitor
    elif args[2] == "monitor_range":
        method = .monitor_range
    elif args[2] == "ellipse_range":
        method = .ellipse_range
    elif args[2] == "cost_range":
        method = .cost_range
    elif args[2] == "tight_first_range":
        method = .tight_first_range
    elif args[2] == "tight_cost_range":
        method = .tight_cost_range
    elif args[2] == "guarded_range":
        method = .guarded_range
    elif args[2] == "deferred_range":
        method = .deferred_range
    elif args[2] == "finest_range":
        method = .finest_range
    elif args[2] == "range" and args[1] == "endpoint":
        method = .ranges
    elif args[2] != "simpson":
        raise Error("Unknown method.")
    var job = Job(method, 0, 1, Int(args[3]), Int(args[4]))
    var target = Int(args[5])
    if args[1] == "endpoint":
        # sqrt is continuous at zero but has no fourth derivative there.
        if method == Method.ranges:
            _measure[_sqrt, _sqrt, False](job, target)
        elif _uses_range(method):
            _time_case[_gauss_range[_sqrt, _sqrt_box]](job, target)
        else:
            raise Error("The endpoint case needs a derivative-free method.")
    elif args[1] == "pole":
        job.lo = Rational(1, 256)
        _run[_inverse_square, _inverse_fourth, _inverse_limit](job, target)
    elif args[1] == "cut":
        job.lo = Rational(1, 256)
        _run[_sqrt, _sqrt_fourth, _sqrt_box](job, target)
    elif args[1] == "exp":
        _run[_exponential, _exponential, _exp_limit](job, target)
    elif args[1] == "scaled":
        _run[_scaled, _scaled, _inflated[32]](job, target)
    elif args[1] == "complex":
        _run[_exponential, _exponential, _complex_exp[False]](job, target)
    elif args[1] == "refused":
        _run[_exponential, _exponential, _complex_exp[True]](job, target)
    elif args[1] == "delayed":
        _run[_exponential, _exponential, _delayed](job, target)
    else:
        raise Error("Unknown workload.")
