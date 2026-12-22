"""Certified rounding, domains and interval inclusion for probability functions."""

from std.testing import TestSuite, assert_true, assert_equal, assert_raises
from apn_mojo import (
    Integer, Rational, Float, Ball, FloatFormat, ArithmeticContext, RoundingMode, BallContext,
    softplus, expit, log_expit, logit, entr, logaddexp, xlogy, xlog1py, rel_entr, kl_div,
)
from apn_mojo import ball, float
from apn_mojo.float._arithmetic import _FloatArgument


def _evaluate(name: String, x: Rational, y: Rational, c: ArithmeticContext) raises -> Float:
    if name == "softplus":
        return softplus(x, context=c)
    if name == "expit":
        return expit(x, context=c)
    if name == "log_expit":
        return log_expit(x, context=c)
    if name == "logit":
        return logit(x, context=c)
    if name == "entr":
        return entr(x, context=c)
    if name == "logaddexp":
        return logaddexp(x, y, context=c)
    if name == "xlogy":
        return xlogy(x, y, context=c)
    if name == "xlog1py":
        return xlog1py(x, y, context=c)
    if name == "rel_entr":
        return rel_entr(x, y, context=c)
    if name == "kl_div":
        return kl_div(x, y, context=c)
    raise Error("unknown fixture name")


def test_correct_rounding_against_arb() raises:
    var modes = [
        RoundingMode.nearest_even, RoundingMode.toward_zero, RoundingMode.toward_positive,
        RoundingMode.toward_negative, RoundingMode.away_from_zero,
    ]
    var text: String
    with open("tests/fixtures/information.txt", "r") as source:
        text = source.read()
    var rows = 0
    for line in text.splitlines():
        var fields = line.split(" ")
        var name = String(fields[0])
        var x = Rational.parse(String(fields[1]))
        var y = Rational.parse(String(fields[2]))
        var lo = Rational.parse(String(fields[3]))
        var hi = Rational.parse(String(fields[4]))
        for p in [7, 53, 137]:
            for mode in modes:
                var c = ArithmeticContext(format=FloatFormat(p), rounding=mode)
                var expected = Float(lo, context=c)
                assert_true(expected.same_representation(Float(hi, context=c)), name)
                try:
                    var actual = _evaluate(name, x, y, c)
                    assert_true(actual.same_representation(expected), String(
                        name, "(", x, ", ", y, ") ", c, " got ", actual, " expected ", expected,
                    ))
                except e:
                    raise Error(String(name, "(", x, ", ", y, ") ", c, " raised ", e))
        rows += 1
    assert_equal(rows, 40)


def test_domains_infinities_and_signed_zeros() raises:
    var zero = Float.zero(negative=True)
    var inf = Float.infinity()
    var nan = Float.nan()
    var one = Float(1)
    assert_true(expit(zero) == Rational(1, 2) and expit(-inf) == 0 and expit(inf) == 1)
    assert_true(softplus(-inf) == 0 and softplus(inf) == inf)
    assert_true(log_expit(-inf) == -inf and log_expit(inf).same_representation(zero))
    assert_true(logaddexp(-inf, -inf) == -inf and logaddexp(inf, -inf) == inf)
    assert_true(logaddexp(zero, -inf).same_representation(zero))
    assert_true(logit(zero) == -inf and logit(one) == inf and logit(Float("0.5")) == 0)
    assert_true(logit(-one).is_nan() and logit(inf).is_nan())
    assert_true(xlogy(zero, -one) == 0 and xlog1py(zero, -inf) == 0)
    assert_true(xlogy(-one, one).signbit() and xlog1py(one, zero).signbit())
    assert_true(xlogy(one, zero) == -inf and xlog1py(-one, -one) == inf)
    assert_true(xlogy(inf, one).is_nan() and xlog1py(inf, zero).is_nan())
    assert_true(xlogy(one, -one).is_nan() and xlog1py(one, -inf).is_nan())
    assert_true(entr(-one) == -inf and entr(inf) == -inf and entr(zero) == 0 and entr(one) == 0)
    assert_true(rel_entr(zero, zero) == 0 and kl_div(zero, one) == one)
    assert_true(rel_entr(-one, one) == inf and kl_div(one, zero) == inf)
    assert_true(rel_entr(one, inf) == -inf and kl_div(one, inf) == inf)
    assert_true(rel_entr(inf, inf).is_nan() and kl_div(inf, inf).is_nan())
    assert_true(xlogy(zero, nan).is_nan() and xlog1py(zero, nan).is_nan())
    assert_true(logaddexp(nan, inf).is_nan() and kl_div(nan, zero).is_nan())


def test_exact_cases_and_traps() raises:
    var c = ArithmeticContext(trap_invalid=True, trap_divide_by_zero=True, trap_inexact=True)
    var third = Rational(1, 3)
    assert_true(kl_div(third, third, context=c) == 0)
    assert_true(rel_entr(Rational(1, 2), Float("0.5"), context=c) == 0)
    assert_true(logit(Rational(1, 2), context=c) == 0)
    assert_true(expit(0, context=c) == Rational(1, 2))
    assert_true(xlogy(0, 0, context=c) == 0 and xlog1py(0, -1, context=c) == 0)
    assert_true(entr(-1, context=c) == -Float.infinity())
    assert_true(rel_entr(3, 0, context=c) == Float.infinity())
    assert_true(xlogy(0, Float.nan(), context=c).is_nan())
    with assert_raises():
        _ = xlog1py(2, -1, context=c)
    with assert_raises():
        _ = xlogy(2, -1, context=c)
    with assert_raises():
        _ = logit(0, context=c)
    with assert_raises():
        _ = softplus(0, context=c)
    with assert_raises(contains="precision budget"):
        _ = expit(1, context=ArithmeticContext(max_precision=2))
    with assert_raises():
        _ = float.entr(third)


def test_extreme_tails_and_close_weights() raises:
    var up = ArithmeticContext(format=FloatFormat.binary64(), rounding=RoundingMode.toward_positive)
    var down = ArithmeticContext(format=FloatFormat.binary64(), rounding=RoundingMode.toward_negative)
    assert_true(expit(10000, context=down) < 1 and expit(10000, context=up) == 1)
    assert_true(softplus(10000, context=up) > 10000 and log_expit(-10000, context=down) < -10000)
    assert_true(logaddexp(-10000, -1, context=up) > -1)
    assert_true(logaddexp(Rational(-50000, 3), 1, context=up) > 1)
    assert_true(expit(Rational(50000, 3), context=down) < 1)
    assert_true(logaddexp(10000, 10000, context=up) < 10001)
    assert_true(expit(-10000, context=up) > 0 and softplus(-10000, context=down) == 0)
    assert_true(log_expit(10000, context=down) < 0 and log_expit(10000, context=up).signbit())
    with assert_raises():
        _ = expit(-10000, context=ArithmeticContext(format=FloatFormat.binary64(), trap_underflow=True))
    var tiny = Rational(Integer(1), Integer(1) << 5000)
    assert_true(expit(tiny, context=up) > Rational(1, 2))
    assert_true(xlog1py(1, tiny, context=ArithmeticContext(rounding=RoundingMode.toward_negative)) < tiny)
    var a = Rational(1) + tiny
    var value = kl_div(a, Rational(1), context=up)
    assert_true(value > 0)
    var wide = ArithmeticContext(format=FloatFormat(80), max_precision=200)
    assert_true(kl_div(a, 1, context=wide) == Float(tiny * tiny / Rational(2), context=wide))
    assert_true(rel_entr(a, 1, context=wide) == Float(tiny, context=wide))
    assert_true(xlogy(1, a, context=wide) == Float(tiny, context=wide))
    assert_true(entr(a, context=wide) == Float(-tiny, context=wide))
    assert_true(logit(Rational(1, 2) + tiny, context=wide) == Float(tiny * Rational(4), context=wide))
    var away = ArithmeticContext(format=FloatFormat(80), rounding=RoundingMode.away_from_zero, max_precision=200)
    assert_true(kl_div(1, Rational(1) - tiny, context=away) > tiny * tiny / Rational(2))
    assert_true(kl_div(a, 1, context=away) == tiny * tiny / Rational(2))
    assert_true(entr(a, context=away) < -tiny)
    assert_true(expit(-(Integer(1) << 90), context=up) > 0)


def _covers(enclosure: Ball, point: _FloatArgument) raises -> Bool:
    return enclosure.is_finite() and ball.contains(enclosure, point)


def test_ball_domains_and_inclusion() raises:
    var unit = Ball.from_interval(0, 1)
    var spread = Ball.from_interval(-10, 10)
    var third = Rational(1, 3)
    assert_true(logit(unit).is_indeterminate() and entr(spread).is_indeterminate())
    assert_true(xlogy(Ball(0), spread).is_exact() and xlog1py(Ball(0), spread).is_exact())
    assert_true(xlogy(Ball(1), unit).is_indeterminate() and xlog1py(Ball(1), spread).is_indeterminate())
    assert_true(kl_div(unit, unit).is_indeterminate() and rel_entr(spread, Ball(1)).is_indeterminate())
    assert_true(_covers(entr(unit), 0) and _covers(entr(unit), third))
    assert_true(_covers(rel_entr(unit, 1), -third) and _covers(kl_div(unit, 1), 1))
    assert_true(_covers(logaddexp(spread, Ball(1)), 5))
    assert_true(_covers(expit(spread), third) and _covers(softplus(spread), 5))
    assert_true(_covers(log_expit(spread), -5))
    assert_true(_covers(expit(Ball.unbounded()), 1))
    assert_true(softplus(Ball.unbounded()).is_unbounded())
    assert_true(expit(Ball.indeterminate()).is_indeterminate())
    assert_true(xlogy(Ball.unbounded(), 1).is_exact())
    assert_true(xlog1py(Ball.unbounded(), 1).is_unbounded())
    # A rational conversion here would need an unrepresentable denominator.
    var tail = softplus(Ball(-(Integer(1) << 90)))
    assert_true(tail.is_finite() and ball.contains_zero(tail) and tail.radius() > 0)
    assert_true(kl_div(Ball(1), 1).is_exact() and logit(Ball(Rational(1, 2))).is_exact())
    var a = Ball.from_interval(Rational(1, 4), Rational(3, 4))
    var b = Ball.from_interval(1, 2)
    for i in range(1, 4):
        var x = Float(Rational(i, 4))
        assert_true(_covers(logit(a), logit(x)))
        assert_true(_covers(entr(a), entr(x)))
        for j in range(1, 3):
            var y = Float(j)
            assert_true(_covers(kl_div(a, b), kl_div(x, y)))
            assert_true(_covers(rel_entr(a, b), rel_entr(x, y)))
            assert_true(_covers(xlogy(a, b), xlogy(x, y)))
            assert_true(_covers(xlog1py(a, b), xlog1py(x, y)))
    assert_equal(ball.kl_div(third, 1, context=BallContext(83)).precision(), 83)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
