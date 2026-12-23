"""Certified unit-interval substitutions for an inverse square-root weight."""

from std.testing import TestSuite, assert_equal, assert_true
from apn_mojo import Ball, BallContext, Rational, ball
from apn_mojo.calculus import IntegralStop, integrate
from measure import Callback


def remove_sqrt[regular: Callback, right: Bool = False](
    t: Ball, /, *, context: BallContext,
) raises -> Ball:
    """Transform g(x)/sqrt(x) or g(x)/sqrt(1-x) on [0, 1].

    Pass the continuous factor g alone. The new callback includes the
    cancelled Jacobian and extends continuously to t = 0.
    """
    var x = ball.square(t, context=context)
    comptime if right:
        x = ball.subtract(1, x, context=context)
    var factor = regular(x, context=context)
    if not factor.is_finite():
        return Ball.indeterminate()
    return ball.multiply(2, factor, context=context)


def _one(x: Ball, /, *, context: BallContext) raises -> Ball:
    return Ball(1, precision=context.precision())


def _linear(x: Ball, /, *, context: BallContext) raises -> Ball:
    return ball.add(1, x, context=context)


def _zero(x: Ball, /, *, context: BallContext) raises -> Ball:
    return Ball(0, precision=context.precision())


def _reciprocal(x: Ball, /, *, context: BallContext) raises -> Ball:
    return ball.divide(1, _linear(x, context=context), context=context)


def _transformed_fourth(t: Ball, /, *, context: BallContext) raises -> Ball:
    # 2/(1+t²) = 1/(1+it) + 1/(1-it). Each fourth derivative has
    # magnitude at most 4! since |1 ± it| >= 1 for real t.
    return Ball.from_interval(-48, 48, precision=context.precision().value())


def _singular(x: Ball, /, *, context: BallContext) raises -> Ball:
    if x.lower_rational() <= 0:
        return Ball.indeterminate()
    return ball.divide(1, ball.sqrt(x, context=context), context=context)


def test_range_includes_cancelled_endpoint() raises:
    var direct = integrate[_singular](0, 1, abs_bits=48, max_evaluations=15)
    assert_true(not direct.enclosure() and direct.unresolved_panel().value()[0] == 0)
    var smooth = integrate[remove_sqrt[_one]](0, 1, abs_bits=48, max_evaluations=1)
    assert_true(smooth.stop() == IntegralStop.goal_met)
    assert_true(ball.contains(smooth.enclosure().value(), 2))
    assert_equal(smooth.evaluations(), 1)


def test_orientation_and_continuous_endpoint_limits() raises:
    var c = BallContext(96)
    assert_true(ball.contains(remove_sqrt[_linear](Ball(0), context=c), 2))
    assert_true(ball.contains(remove_sqrt[_linear, True](Ball(0), context=c), 4))
    var a = integrate[remove_sqrt[_linear], _zero](0, 1, abs_bits=64, max_evaluations=4)
    var b = integrate[remove_sqrt[_linear, True], _zero](0, 1, abs_bits=64, max_evaluations=4)
    assert_true(a.stop() == IntegralStop.goal_met and b.stop() == IntegralStop.goal_met)
    assert_true(ball.contains(a.enclosure().value(), Rational(8, 3)))
    assert_true(ball.contains(b.enclosure().value(), Rational(10, 3)))
    assert_equal(a.evaluations(), 4)
    assert_equal(b.evaluations(), 4)


def test_transformed_derivative_and_budget() raises:
    var half_pi = ball.divide(ball.pi_ball(128), 2, context=BallContext(128))
    for budget in [1, 4, 1024]:
        var r = integrate[remove_sqrt[_reciprocal], _transformed_fourth](
            0, 1, abs_bits=32, max_evaluations=budget,
        )
        assert_true(ball.contains_ball(r.enclosure().value(), half_pi))
        assert_true(r.evaluations() <= budget)
        assert_equal(r.stop() == IntegralStop.goal_met, budget == 1024)


def test_unresolved_factor_stays_unresolved() raises:
    var r = integrate[remove_sqrt[_singular]](0, 1, abs_bits=32, max_evaluations=15)
    assert_true(r.stop() == IntegralStop.evaluation_limit and not r.enclosure())
    assert_equal(r.evaluations(), 15)
    assert_true(r.unresolved_panel().value()[0] == 0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
