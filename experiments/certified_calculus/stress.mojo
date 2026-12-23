"""Print exact callback and result traces for comparing integration builds."""

from std.testing import assert_equal, assert_true
from apn_mojo import Ball, BallContext, Integer, Rational, ball
from apn_mojo.calculus import IntegralStop, integrate
from probe import _fifth, _fourth_of_fifth

comptime Callback = def(Ball, /, *, context: BallContext) raises thin -> Ball


def _trace[f: Callback, derivative: Bool](x: Ball, /, *, context: BallContext) raises -> Ball:
    assert_equal(x.precision(), context.precision().value())
    print("call", derivative, x.precision(), x.lower_rational(), x.upper_rational())
    return f(x, context=context)


def _zero(x: Ball, /, *, context: BallContext) raises -> Ball:
    return Ball(0, precision=context.precision())


def _one_third(x: Ball, /, *, context: BallContext) raises -> Ball:
    return Ball(Rational(1, 3), precision=context.precision())


def _concentrated[side: Int](x: Ball, /, *, context: BallContext) raises -> Ball:
    # A valid fourth derivative enclosure for zero. Refine just one path.
    var q = Rational(side, 3)
    if ball.contains(x, q):
        return Ball.from_interval(-1, 1, precision=context.precision().value())
    return _zero(x, context=context)


def _mixed(x: Ball, /, *, context: BallContext) raises -> Ball:
    # Force range panels above smooth children and alongside them.
    var mid = x.midpoint_rational()
    if x.radius() > Rational(1, 8) or (mid > 0 and mid < Rational(1, 3)):
        return Ball.indeterminate()
    return _fourth_of_fifth(x, context=context)


def _holes(x: Ball, /, *, context: BallContext) raises -> Ball:
    if x.radius() > Rational(1, 4):
        return Ball.unbounded()
    if x.is_exact() and (x.midpoint_rational() == Rational(1, 2) or x.midpoint_rational() == 1):
        return Ball.indeterminate()
    return _fifth(x, context=context)


def _solve[f: Callback, fourth: Callback](
    name: StaticString, a: Rational, b: Rational, exact: Rational,
    goal: Int, budget: Int, c: BallContext,
) raises:
    print("case", name, goal, budget)
    var result = integrate[_trace[f, False], _trace[fourth, True]](
        a, b, abs_bits=goal, max_evaluations=budget, context=c,
    )
    assert_true(result.evaluations() <= budget)
    var met = result.stop() == IntegralStop.goal_met
    var capped = result.stop() == IntegralStop.precision_limit
    if result.enclosure():
        var area = result.enclosure().value()
        assert_true(ball.contains(area, exact) and not result.unresolved_panel())
        assert_equal(met, area.radius() <= Rational(1, Integer(1) << goal))
        print("bound", met, capped, result.evaluations(), result.precision(), area.lower_rational(), area.upper_rational())
    else:
        var lo, hi = result.unresolved_panel().value()
        assert_true(not met and a <= lo and lo < hi and hi <= b)
        print("gap", met, capped, result.evaluations(), result.precision(), lo, hi)


def _deep[side: Int](budget: Int) raises:
    _solve[_zero, _concentrated[side]](
        "path", 0, 1, 0, 1536, budget, BallContext(384, max_precision=384),
    )


def _varied(budget: Int) raises:
    var c = BallContext(80, max_precision=80)
    _solve[_holes, _mixed]("gaps", 0, 1, Rational(1, 6), 64, budget, c)
    _solve[_fifth, _fourth_of_fifth]("smooth", 0, 1, Rational(1, 6), 64, budget, c)
    var a = Rational(-2, 3)
    var b = Rational(5, 7)
    _solve[_fifth, _mixed]("mixed", a, b, (b ** 6 - a ** 6) / 6, 64, budget, c)


def main() raises:
    for budget in range(1, 129):
        _varied(budget)
        _solve[_one_third, _zero](
            "retry", 0, 1, Rational(1, 3), 48, budget, BallContext(8, max_precision=64),
        )
        _solve[_one_third, _zero](
            "cap", 0, 1, Rational(1, 3), 48, budget, BallContext(8, max_precision=24),
        )
    for boundary in [512, 1024, 2048]:
        for budget in range(boundary - 5, boundary + 6):
            _varied(budget)
    for budget in [509, 510, 511, 512, 513, 514, 1021, 1022, 1023, 1024, 1025, 1026, 1280]:
        _deep[0](budget)
        _deep[1](budget)
        _deep[3](budget)
