"""Check a possible overload set and print coverage at budget boundaries.

The first two overloads forward to the current API. The other two are
experimental. Keep the four definitions together to test Mojo dispatch.
"""

from std.testing import assert_equal, assert_true
from apn_mojo import Ball, BallContext, ComplexBall, Rational, ball
from apn_mojo.calculus import IntegralResult, IntegralStop, integrate as real_integrate
from apn_mojo.calculus._evaluation import _Evaluator
from apn_mojo.calculus.integration import _integrate
from checks import _one, _zero, _reject
from rule import Adaptive, Certificate, RangeAdaptive


def integrate[f: _Evaluator](
    a: Rational, b: Rational, *, abs_bits: Int, max_evaluations: Int,
    context: Optional[BallContext] = None, breakpoints: List[Rational] = List[Rational](),
) raises -> IntegralResult:
    return real_integrate[f](
        a, b, abs_bits=abs_bits, max_evaluations=max_evaluations, context=context, breakpoints=breakpoints,
    )


def integrate[f: _Evaluator, fourth: _Evaluator](
    a: Rational, b: Rational, *, abs_bits: Int, max_evaluations: Int,
    context: Optional[BallContext] = None, breakpoints: List[Rational] = List[Rational](),
) raises -> IntegralResult:
    return real_integrate[f, fourth](
        a, b, abs_bits=abs_bits, max_evaluations=max_evaluations, context=context, breakpoints=breakpoints,
    )


def integrate[f: _Evaluator, *, analytic_bound: Certificate](
    a: Rational, b: Rational, *, abs_bits: Int, max_evaluations: Int,
    context: Optional[BallContext] = None, breakpoints: List[Rational] = List[Rational](),
) raises -> IntegralResult:
    var rule = RangeAdaptive[f, analytic_bound](abs_bits, keep_wider=True, selection=.guarded, delay_grid=True)
    return _integrate(rule, a, b, abs_bits, max_evaluations, context, breakpoints)


def integrate[f: _Evaluator, fourth: _Evaluator, *, analytic_bound: Certificate](
    a: Rational, b: Rational, *, abs_bits: Int, max_evaluations: Int,
    context: Optional[BallContext] = None, breakpoints: List[Rational] = List[Rational](),
) raises -> IntegralResult:
    var rule = Adaptive[f, fourth, analytic_bound](abs_bits, keep_wider=True, selection=.guarded, delay_grid=True)
    return _integrate(rule, a, b, abs_bits, max_evaluations, context, breakpoints)


def _unit(z: ComplexBall, /, *, context: BallContext) raises -> Optional[Rational]:
    return Rational(1)


def _at_16(z: ComplexBall, /, *, context: BallContext) raises -> Optional[Rational]:
    if context.precision().value() < 16:
        return None
    return Rational(1)


def _loose(x: Ball, /, *, context: BallContext) raises -> Ball:
    # A valid but deliberately weak range enclosure for the constant one.
    if x.upper_rational() - x.lower_rational() >= Rational(1, 16):
        return Ball.from_interval(0, 2, precision=context.precision().value())
    return _one(x, context=context)


def _last_misses(x: Ball, /, *, context: BallContext) raises -> Ball:
    # Refuse just the last node on [0, 1/2]. Both whole pieces are easy.
    if x.lower_rational() > Rational(9, 20) and x.upper_rational() < Rational(1, 2):
        return Ball.indeterminate()
    return _one(x, context=context)


def _report(name: String, budget: Int, goal: Int, r: IntegralResult) raises:
    assert_true(r.evaluations() <= budget)
    if r.enclosure():
        var area = r.enclosure().value()
        assert_true(ball.contains(area, 1))
        assert_equal(r.stop() == IntegralStop.goal_met, area.radius() <= Rational(1, 1 << goal))
    else:
        assert_true(r.stop() != IntegralStop.goal_met and r.unresolved_panel())
    print(name, budget, r.evaluations(), r.precision(), r.stop() == IntegralStop.goal_met, Bool(r.enclosure()))


def main() raises:
    # Dispatch the two current forms and both proposed specializations.
    var a = integrate[_one](0, 1, abs_bits=8, max_evaluations=24)
    var b = integrate[_one, _zero](0, 1, abs_bits=8, max_evaluations=24)
    var c = integrate[_one, analytic_bound=_reject](0, 1, abs_bits=8, max_evaluations=24)
    var d = integrate[_one, _zero, analytic_bound=_reject](0, 1, abs_bits=8, max_evaluations=24)
    assert_equal(a.evaluations(), 1)
    assert_equal(b.evaluations(), 4)
    assert_equal(c.evaluations(), 2)
    assert_equal(d.evaluations(), 5)
    var cuts: List[Rational] = [Rational(1, 2)]
    print("case budget calls precision goal covered")
    for budget in [4, 5, 6]:
        var result = integrate[_loose, analytic_bound=_unit](0, 1, abs_bits=8, max_evaluations=budget)
        _report("fit", budget, 8, result)
    for budget in [5, 6, 7]:
        var result = integrate[_last_misses, analytic_bound=_unit](
            0, 1, abs_bits=8, max_evaluations=budget, breakpoints=cuts,
        )
        _report("node", budget, 8, result)
    for budget in [18, 19, 20, 24, 32, 64]:
        var result = integrate[_loose, analytic_bound=_at_16](
            0, 1, abs_bits=10, max_evaluations=budget, breakpoints=cuts,
            context=BallContext(8, max_precision=16),
        )
        _report("retry", budget, 10, result)
