"""Enclosures for the internal Ball dot product used by hyp2f1."""

from std.testing import TestSuite, assert_equal, assert_true
from apn_mojo import ArithmeticContext, Ball, Float, FloatFormat, Integer, Rational, ldexp
from apn_mojo.ball._dot import _ball_dot


def _check(initial: Ball, xs: List[Ball], ys: List[Ball], bits: Int) raises:
    # Evaluate the full interval product independently at all four corners.
    var low = initial.lower_rational()
    var high = initial.upper_rational()
    for i in range(len(xs)):
        var a = xs[i].lower_rational()
        var b = xs[i].upper_rational()
        var c = ys[i].lower_rational()
        var d = ys[i].upper_rational()
        var lower = a * c
        var upper = lower
        for value in [a * d, b * c, b * d]:
            if value < lower:
                lower = value
            if value > upper:
                upper = value
        low += lower
        high += upper
    var result = _ball_dot(initial, xs, ys, bits)
    assert_true(result.is_finite())
    assert_equal(result.precision(), bits)
    assert_true(result.lower_rational() <= low)
    assert_true(high <= result.upper_rational())


def test_last_product_bit_survives_cancellation() raises:
    # m(m-2) - (m-1)^2 = -1. Rounding the products separately loses it.
    for p in [2, 53, 63, 64, 65, 127, 128, 129, 191, 192, 255, 256, 257, 512, 1023, 1024]:
        var m = (Integer(1) << p) - 1
        var a = Ball(m, precision=p)
        var b = Ball(m - 1, precision=p)
        var c = Ball(m - 2, precision=p)
        var result = _ball_dot(Ball(0), [a, -b], [c, b], p)
        assert_true(result.is_exact())
        assert_equal(result.midpoint(), Float(-1))
        var cancelled = _ball_dot(Ball(1), [a, -b], [c, b], p)
        assert_true(cancelled.is_exact() and cancelled.midpoint().is_zero())


def test_final_rounding_carries_into_a_new_exponent() raises:
    # The tie is between an all-ones significand and the next power of two.
    for p in [2, 53, 63, 64, 65, 127, 128, 129, 255, 256, 257, 1024]:
        var power = Integer(1) << p
        for sign in [-1, 1]:
            var initial = Ball(Rational(sign, 2), precision=p)
            var x = Ball((power - 1) * sign, precision=p)
            var result = _ball_dot(initial, [x], [Ball(1, precision=p)], p)
            var exact = Rational((2 * power - 1) * sign, 2)
            assert_equal(result.midpoint(), Float(power * sign))
            assert_true(result.lower_rational() <= exact and exact <= result.upper_rational())


def test_carry_limb_and_final_rounding() raises:
    for p in [64, 128, 192, 256, 512, 1024]:
        var m = (Integer(1) << p) - 1
        var x = Ball(m, precision=p)
        var xs = List[Ball](length=257, fill=x)
        var n = m * m * 257 + m
        var result = _ball_dot(x, xs, xs, p)
        assert_equal(result.midpoint(), Float(n, context=ArithmeticContext(format=FloatFormat(p))))
        assert_true(result.lower_rational() <= Rational(n) and result.upper_rational() >= Rational(n))


def test_alignment_and_radius_at_limb_boundaries() raises:
    var initial = Ball(Rational(-3, 8), Rational(1, 32), precision=257)
    for p in [53, 128, 129, 192, 256, 513, 1024, 1025]:
        var c = ArithmeticContext(format=FloatFormat(p))
        var m = (Integer(1) << p) - 1
        var a = Ball(ldexp(m, -p, context=c), ldexp(1, -p - 5, context=c))
        var xs = List[Ball]()
        var ys = List[Ball]()
        for gap in [0, 1, 63, 64, 65, 127, 128, 129, 191, 192, 193, 511, 512, 513, 2113]:
            var y = ldexp(m, -p - gap, context=c)
            xs.append(-a if gap % 3 == 0 else a)
            ys.append(Ball(y, ldexp(1, -p - gap - 7, context=c)))
        _check(initial, xs, ys, p)
        _check(-initial, xs, ys, 17)


def _sample(i: Int) raises -> Ball:
    # Mix operand widths independently of the requested result width.
    var sizes = [
        1, 2, 7, 31, 32, 53, 63, 64, 65, 80, 127, 128, 129, 160, 191, 192,
        193, 255, 256, 257, 320, 511, 512, 513, 999, 1023, 1024,
    ]
    var p = sizes[(i * 577 + i // 29) % len(sizes)]
    var e = (i * 149 + i // 3) % 257 - 128
    if i % 31 == 0:
        e -= 2048
    var top = Integer(1) << (p - 1)
    var m = top + (top - 1) // (1 + i % 13)
    var c = ArithmeticContext(format=FloatFormat(p))
    var x = ldexp(-m if i % 7 < 3 else m, e - p, context=c)
    if i % 5 < 2:
        return Ball(x)
    return Ball(x, ldexp(1, e - p - i % 13, context=c))


def test_mixed_width_enclosures() raises:
    var targets = [2, 3, 32, 53, 63, 64, 65, 127, 128, 129, 194, 256, 320, 513, 1023, 1024]
    for k in range(2048):
        var initial = _sample(k * 223 + 3)
        var xs = List[Ball]()
        var ys = List[Ball]()
        for i in range(1 + k % 9):
            xs.append(_sample(k * 557 + i * 123 + 1))
            ys.append(_sample(k * 113 + i * 131 + 2))
        _check(initial, xs, ys, targets[k % len(targets)])


def test_subunit_terms_and_partial_limbs_are_charged_to_radius() raises:
    var p = 192
    var one = Ball(1, precision=p)
    var zero = Ball(0, precision=p)
    var unit = 2 - (2 * p + 64)
    var c = ArithmeticContext(format=FloatFormat(p))
    var tiny = Ball(ldexp(1, unit - 1, context=c))
    var step = ldexp(1, unit, context=c)
    var a = _ball_dot(zero, [one, -one, tiny], [one, one, one], p)
    assert_true(a.midpoint().is_zero())
    assert_equal(a.radius(), step)
    var b = _ball_dot(-tiny, [one, -one, tiny], [one, one, one], p)
    assert_equal(b.radius(), step + step)
    var partial = Ball(ldexp(3, unit - 1, context=c))
    var d = _ball_dot(zero, [one, -one, -partial], [one, one, one], p)
    assert_equal(d.midpoint(), -step)
    assert_equal(d.radius(), step)
    var exact = _ball_dot(zero, [one, -one, Ball(step)], [one, one, one], p)
    assert_true(exact.is_exact())
    assert_equal(exact.midpoint(), step)


def test_mixed_precision_and_exceptional_inputs() raises:
    var m = (Integer(1) << 1024) - 1
    var big = Ball(m, precision=1024)
    var small = Ball(Rational(3, 4), precision=37)
    var zero = Ball(0)
    _check(-big, [big, small], [small, big], 129)
    _check(Ball(2), [Ball(0, 1), small], [big, small], 192)
    _check(zero, [big], [Ball(m, precision=1025)], 192)
    var empty = _ball_dot(small, [], [], 37)
    assert_true(empty.same_representation(small))
    assert_true(_ball_dot(zero, [Ball.indeterminate()], [small], 192).is_indeterminate())
    assert_true(_ball_dot(zero, [Ball.unbounded()], [small], 192).is_unbounded())
    assert_true(_ball_dot(zero, [Ball.unbounded()], [zero], 192).is_exact())


def test_extreme_exponents_respect_ball_limits() raises:
    var p = 192
    var c = ArithmeticContext(format=FloatFormat(p))
    var high = Ball(ldexp(1, FloatFormat.DEFAULT_EMAX - 1, context=c))
    var low = Ball(ldexp(1, FloatFormat.DEFAULT_EMIN - 1, context=c))
    var zero = Ball(0)
    var one = Ball(1, precision=p)
    assert_true(_ball_dot(zero, [high], [high], p).is_unbounded())
    var underflow = _ball_dot(zero, [low], [low], p)
    assert_true(underflow.is_finite() and not underflow.is_exact())
    var gap = _ball_dot(zero, [one, -one, low], [one, one, low], p)
    assert_true(gap.midpoint().is_zero() and gap.radius() > Float(0))


def test_tiny_input_radii_do_not_hide_larger_terms() raises:
    # (1 + r)^2 exceeds 1 + 2r even when r^2 is below the exponent range.
    for gap in [0, 1, 29, 30, 31, 60]:
        var r = ldexp(Float(1), FloatFormat.DEFAULT_EMIN - 1 + gap)
        var twice = ldexp(r, 1)
        for p in [53, 128, 129, 256, 1024]:
            var a = Ball(1, r, precision=p)
            var square = a * a
            var result = _ball_dot(Ball(0), [a], [a], p)
            assert_true(square.is_finite() and square.radius() > twice)
            assert_true(result.same_representation(square))
    var low = ldexp(Float(1), FloatFormat.DEFAULT_EMIN - 1)
    var high = ldexp(Float(1), FloatFormat.DEFAULT_EMAX - 1)
    var tiny = Ball(0, low)
    assert_equal((tiny * tiny).radius(), low)
    var spread = Ball(high, low) * Ball(low, 1)
    assert_true(spread.is_finite() and spread.radius() > high)
    assert_true((Ball(0, high) * Ball(0, high)).is_unbounded())


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
