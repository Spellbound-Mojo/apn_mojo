"""Design checks for certified real calculus, using only APN's public API.

Both checks exercise the public solvers. The integration comparison fixes
the domain, function and callback budgets while each rule chooses its panels.
"""

from std.testing import assert_equal, assert_true
from apn_mojo import Ball, BallContext, Integer, Rational, ball
from apn_mojo.calculus import IntegralStop, RootStop, bracket_root, integrate


def _squared_minus_two(x: Ball, /, *, context: BallContext) raises -> Ball:
    return ball.subtract(ball.square(x, context=context), 2, context=context)


def _three_x_minus_one(x: Ball, /, *, context: BallContext) raises -> Ball:
    return ball.subtract(ball.multiply(3, x, context=context), 1, context=context)


def _exponential(x: Ball, /, *, context: BallContext) raises -> Ball:
    return ball.exp(x, context=context)


def _fifth(x: Ball, /, *, context: BallContext) raises -> Ball:
    return ball.pow_int(x, 5, context=context)


def _fourth_of_fifth(x: Ball, /, *, context: BallContext) raises -> Ball:
    return ball.multiply(120, x, context=context)


def _check_geometry() raises:
    # Even an accurate midpoint cannot encode a third in the radius.
    for bits in [64, 128, 256]:
        var end = Rational(1, 3)
        var panel = Ball.from_interval(0, end, precision=bits)
        assert_true(panel.lower_rational() < 0 and panel.upper_rational() > end)
        assert_true(ball.sqrt(panel).is_indeterminate())
        var context = BallContext(bits)
        var residual = _three_x_minus_one(Ball(end, precision=bits), context=context)
        assert_true(ball.contains_zero(residual) and not residual.is_exact())
        # The midpoint of [0, 2/3] is undecidable by this evaluator.
        # Its quarter points still bracket a root on a smaller interval.
        var left = _three_x_minus_one(Ball(end / 2, precision=bits), context=context)
        var right = _three_x_minus_one(Ball(Rational(1, 2), precision=bits), context=context)
        assert_true(left.certainly_negative() and right.certainly_positive())
        print("bits", bits, "lower end of [0, 1/3]", panel.lower())
    # A sign change across a pole cannot serve as a root certificate.
    assert_true(ball.divide(1, Ball(-1)).certainly_negative())
    assert_true(ball.divide(1, Ball(1)).certainly_positive())
    var pole = ball.divide(1, Ball.from_interval(-1, 1))
    assert_true(not pole.is_finite() and ball.contains_zero(pole))


def _check_brackets() raises:
    # The derivative of x**2 - 2 excludes zero over the *original* interval.
    var derivative = ball.multiply(2, Ball.from_interval(1, 2))
    assert_true(derivative.certainly_positive())
    var goal = Rational(Integer(1), Integer(1) << 80)
    for limits in [(24, 100), (128, 10), (128, 100)]:
        var result = bracket_root[_squared_minus_two](
            1, 2, width_bits=80, max_evaluations=limits[1],
            context=BallContext(24, max_precision=limits[0]),
        )
        var lo, hi = result.bounds().value()
        var used = result.evaluations()
        var bits = result.precision()
        assert_equal(result.stop() == RootStop.goal_met, limits == (128, 100))
        assert_true(lo * lo < 2 and hi * hi > 2)
        assert_true(used <= limits[1] and bits <= limits[0])
        assert_equal(hi - lo <= goal, limits == (128, 100))
        print("root", "bits", bits, "calls", used, "width", hi - lo)


def _check_integrals() raises:
    # Bound e - 1 independently with the first 40 terms of its series.
    # After term 40 each successive ratio is at most 1/41.
    var lower = Rational(0)
    var term = Rational(1)
    for k in range(1, 41):
        term = term / Rational(k)
        lower = lower + term
    var upper = lower + term / 40
    var context = BallContext(96, max_precision=96)
    print("calls  range_bits  simpson_bits")
    for budget in [4, 16, 64, 193, 768]:
        var plain = integrate[_exponential](0, 1, abs_bits=80, max_evaluations=budget, context=context)
        var smooth = integrate[_exponential, _exponential](
            0, 1, abs_bits=80, max_evaluations=budget, context=context,
        )
        assert_equal(plain.evaluations(), budget)
        assert_equal(smooth.evaluations(), budget)
        assert_true(plain.stop() == IntegralStop.evaluation_limit)
        assert_true(smooth.stop() == IntegralStop.evaluation_limit)
        var a = plain.enclosure().value()
        var b = smooth.enclosure().value()
        assert_true(a.lower_rational() <= lower and upper <= a.upper_rational())
        assert_true(b.lower_rational() <= lower and upper <= b.upper_rational())
        print(budget, a.accuracy_bits(), b.accuracy_bits())
        if budget == 768:
            assert_true(b.accuracy_bits() >= 40 and a.accuracy_bits() < 10)
    var example = integrate[_exponential, _exponential](0, 1, abs_bits=40, max_evaluations=512)
    assert_true(example.stop() == IntegralStop.goal_met)
    print("40-bit example", example.evaluations(), "calls at", example.precision(), "bits")
    var x = integrate[_fifth](0, 1, abs_bits=50, max_evaluations=32, context=context)
    var y = integrate[_fifth, _fourth_of_fifth](0, 1, abs_bits=50, max_evaluations=32, context=context)
    assert_true(ball.contains(x.enclosure().value(), Rational(1, 6)))
    assert_true(ball.contains(y.enclosure().value(), Rational(1, 6)))
    # Increasing precision cannot remove the variation of exp on [0, 1].
    var coarse = integrate[_exponential](0, 1, abs_bits=80, max_evaluations=1, context=BallContext(256))
    assert_true(coarse.enclosure().value().radius() > Rational(1, 2))


def main() raises:
    _check_geometry()
    _check_brackets()
    _check_integrals()
