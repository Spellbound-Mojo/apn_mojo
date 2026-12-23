"""Adversarial checks on the analytic contract, arithmetic and fallback."""

from std.testing import TestSuite, assert_equal, assert_raises, assert_true
from apn_mojo import Ball, BallContext, ComplexBall, Integer, Rational, ball
from apn_mojo.calculus import IntegralStop, integrate
from probe import _fifth, _fourth_of_fifth
from worker import _fifth_limit
from cases import _inverse_fourth, _inverse_limit, _inverse_square, _sqrt, _sqrt_box, _sqrt_fourth
from rule import Trial, attempt


def _one(x: Ball, /, *, context: BallContext) raises -> Ball:
    return Ball(1, precision=context.precision())


def _zero(x: Ball, /, *, context: BallContext) raises -> Ball:
    return Ball(0, precision=context.precision())


def _fail(x: Ball, /, *, context: BallContext) raises -> Ball:
    raise Error("unexpected real callback")


def _one_box(z: ComplexBall, /, *, context: BallContext) raises -> Optional[Rational]:
    assert_equal(z.real().lower_rational(), Rational(-9, 16))
    assert_equal(z.real().upper_rational(), Rational(25, 16))
    assert_equal(z.imag().lower_rational(), Rational(-15, 16))
    assert_equal(z.imag().upper_rational(), Rational(15, 16))
    return Rational(1)


def _reject(z: ComplexBall, /, *, context: BallContext) raises -> Optional[Rational]:
    return None


def _negative(z: ComplexBall, /, *, context: BallContext) raises -> Optional[Rational]:
    return Rational(-1)


def _exception(z: ComplexBall, /, *, context: BallContext) raises -> Optional[Rational]:
    raise Error("certificate failed")


def _eighth(x: Ball, /, *, context: BallContext) raises -> Ball:
    return ball.pow_int(x, 8, context=context)


def _eighth_limit(z: ComplexBall, /, *, context: BallContext) raises -> Optional[Rational]:
    var m = z.real().magnitude_upper().to_rational_exact() + z.imag().magnitude_upper().to_rational_exact()
    return m ** 8


def _wide(x: Ball, /, *, context: BallContext) raises -> Ball:
    return Ball.from_interval(0, 1, precision=context.precision().value())


def _unknown(x: Ball, /, *, context: BallContext) raises -> Ball:
    return Ball.indeterminate()


def _last_node_unknown(x: Ball, /, *, context: BallContext) raises -> Ball:
    if x.lower_rational() > Rational(9, 10):
        return Ball.indeterminate()
    return _one(x, context=context)


def _check(t: Trial, exact: Rational, goal: Int, budget: Int) raises:
    assert_true(t.result.evaluations() <= budget)
    var area = t.result.enclosure().value()
    assert_true(ball.contains(area, exact))
    assert_equal(t.result.stop() == IntegralStop.goal_met, area.radius() <= Rational(1, Integer(1) << goal))


def test_mapping_and_all_small_budgets() raises:
    for budget in range(1, 19):
        var t = attempt[_fifth, _fourth_of_fifth, _fifth_limit](
            0, 1, abs_bits=40, max_evaluations=budget,
        )
        _check(t, Rational(1, 6), 40, budget)
        assert_equal(t.order, 16 if budget >= 17 else 0)
        if t.order:
            assert_equal(t.result.evaluations(), 17)
    for a in [Rational(-2, 3), Rational(-5, 7), Rational(1, 3)]:
        var b = Rational(5, 7)
        var t = attempt[_fifth, _fail, _fifth_limit](a, b, abs_bits=70, max_evaluations=29)
        _check(t, (b ** 6 - a ** 6) / 6, 70, 29)
        assert_true(t.order > 0)


def test_the_remainder_is_needed_beyond_degree_seven() raises:
    var t = attempt[_eighth, _fail, _eighth_limit](
        Rational(-1, 2), Rational(1, 2), abs_bits=3, max_evaluations=5,
    )
    assert_equal(t.order, 4)
    var exact = Rational(1, 2304)
    _check(t, exact, 3, 5)
    # Four nodes alone miss this integral even with exact arithmetic.
    var y = t.result.enclosure().value()
    assert_true(abs(y.midpoint_rational() - exact) > Rational(1, 1000000))
    assert_true(y.radius() >= Rational(25 * 256, 65536))


def test_box_refusal_and_branch_cut_use_simpson_budget() raises:
    var a = Rational(1, 4)
    var expected = integrate[_sqrt, _sqrt_fourth](a, 1, abs_bits=16, max_evaluations=255)
    var t = attempt[_sqrt, _sqrt_fourth, _sqrt_box](a, 1, abs_bits=16, max_evaluations=256)
    assert_equal(t.order, 0)
    assert_equal(t.result.evaluations(), expected.evaluations() + 1)
    _check(t, Rational(7, 12), 16, 256)
    assert_true(t.result.stop() == IntegralStop.goal_met)
    var refused = attempt[_one, _zero, _reject](0, 1, abs_bits=40, max_evaluations=5)
    _check(refused, 1, 40, 5)
    assert_equal(refused.result.evaluations(), 5)


def test_nonfinite_nodes_and_imprecise_answers_keep_evidence() raises:
    var missing = attempt[_unknown, _zero, _one_box](0, 1, abs_bits=8, max_evaluations=5)
    assert_equal(missing.order, 0)
    assert_equal(missing.result.evaluations(), 5)
    assert_true(missing.result.unresolved_panel())
    for budget in [5, 6]:
        var t = attempt[_wide, _zero, _one_box](0, 1, abs_bits=8, max_evaluations=budget)
        assert_equal(t.order, 0)
        _check(t, 1, 8, budget)
        assert_true(t.result.stop() == IntegralStop.evaluation_limit)
    var large = attempt[_one, _zero, _one_box](
        0, 1, abs_bits=1_000_000_000, max_evaluations=5, context=BallContext(max_precision=32),
    )
    assert_equal(large.order, 0)
    assert_true(large.result.evaluations() <= 5)


def test_failed_last_node_never_returns_a_partial_sum() raises:
    var empty = attempt[_last_node_unknown, _zero, _one_box](0, 1, abs_bits=8, max_evaluations=5)
    assert_equal(empty.result.evaluations(), 5)
    assert_true(not empty.result.enclosure() and empty.result.stop() == IntegralStop.evaluation_limit)
    var lo, hi = empty.result.unresolved_panel().value()
    assert_true(lo == 0 and hi == 1)
    var recovered = attempt[_last_node_unknown, _zero, _one_box](0, 1, abs_bits=8, max_evaluations=6)
    _check(recovered, 1, 8, 6)
    assert_equal(recovered.order, 0)
    assert_equal(recovered.result.evaluations(), 6)


def test_pole_in_extended_box_and_wide_interval() raises:
    # Both real intervals exclude zero. Only the first rectangle contains the pole.
    var near = attempt[_inverse_square, _inverse_fourth, _inverse_limit](
        Rational(1, 4), 1, abs_bits=16, max_evaluations=1000,
    )
    _check(near, 3, 16, 1000)
    assert_true(near.result.stop() == IntegralStop.goal_met and near.order == 0)
    var far = attempt[_inverse_square, _fail, _inverse_limit](4, 8, abs_bits=64, max_evaluations=29)
    _check(far, Rational(1, 8), 64, 29)
    assert_true(far.order > 0)


def test_argument_checks_and_errors() raises:
    var exact = attempt[_one, _fail, _one_box](0, 1, abs_bits=8, max_evaluations=5)
    _check(exact, 1, 8, 5)
    assert_equal(exact.order, 4)
    var empty = attempt[_fail, _fail, _exception](2, 2, abs_bits=32, max_evaluations=5)
    assert_equal(empty.result.evaluations(), 0)
    with assert_raises(contains="ordered endpoints"):
        _ = attempt[_fail, _fail, _exception](2, 0, abs_bits=8, max_evaluations=5)
    with assert_raises(contains="certificate failed"):
        _ = attempt[_one, _zero, _exception](0, 1, abs_bits=8, max_evaluations=5)
    with assert_raises(contains="nonnegative"):
        _ = attempt[_one, _zero, _negative](0, 1, abs_bits=8, max_evaluations=5)
    with assert_raises(contains="unexpected real callback"):
        _ = attempt[_fail, _zero, _one_box](0, 1, abs_bits=8, max_evaluations=5)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
