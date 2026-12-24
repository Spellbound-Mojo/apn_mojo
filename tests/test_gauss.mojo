"""Exercise the named analytic proof through the public integration API."""

from std.testing import TestSuite, assert_equal, assert_raises, assert_true
from apn_mojo import Ball, BallContext, ComplexBall, Integer, Rational, ball
from apn_mojo.calculus import IntegralResult, IntegralStop, integrate


def _one(x: Ball, /, *, context: BallContext) raises -> Ball:
    return Ball(1, precision=context.precision())


def _zero(x: Ball, /, *, context: BallContext) raises -> Ball:
    return Ball(0, precision=context.precision())


def _fail(x: Ball, /, *, context: BallContext) raises -> Ball:
    raise Error("unexpected real callback")


def _unit(z: ComplexBall, /, *, context: BallContext) raises -> Optional[Rational]:
    return Rational(1)


def _decline(z: ComplexBall, /, *, context: BallContext) raises -> Optional[Rational]:
    return None


def _invalid(z: ComplexBall, /, *, context: BallContext) raises -> Optional[Rational]:
    return Rational(-1)


def _error(z: ComplexBall, /, *, context: BallContext) raises -> Optional[Rational]:
    raise Error("proof failed")


def _check(r: IntegralResult, exact: Rational, bits: Int, budget: Int) raises:
    assert_true(r.evaluations() <= budget)
    var area = r.enclosure().value()
    assert_true(ball.contains(area, exact))
    assert_equal(r.stop() == IntegralStop.goal_met, area.radius() <= Rational(1, Integer(1) << bits))
    assert_true(not r.unresolved_panel())


def test_named_proof_and_both_real_fallbacks() raises:
    var a = integrate[_one](0, 1, abs_bits=8, max_evaluations=5)
    var b = integrate[_one, _zero](0, 1, abs_bits=8, max_evaluations=5)
    var c = integrate[_one, analytic_bound=_decline](0, 1, abs_bits=8, max_evaluations=5)
    var d = integrate[_one, _zero, analytic_bound=_decline](0, 1, abs_bits=8, max_evaluations=5)
    var e = integrate[_one, _fail, analytic_bound=_unit](0, 1, abs_bits=8, max_evaluations=5)
    for r in [a, b, c, d, e]:
        _check(r, 1, 8, 5)
        assert_true(r.stop() == IntegralStop.goal_met)
    assert_equal(a.evaluations(), 1)
    assert_equal(b.evaluations(), 4)
    assert_equal(c.evaluations(), 2)
    assert_equal(d.evaluations(), 5)
    assert_equal(e.evaluations(), 5)


def test_check_inputs_before_callbacks_and_preserve_exceptions() raises:
    var empty = integrate[_fail, analytic_bound=_error](0, 0, abs_bits=40, max_evaluations=5)
    _check(empty, 0, 40, 5)
    assert_equal(empty.evaluations(), 0)
    with assert_raises(contains="ordered endpoints"):
        _ = integrate[_fail, analytic_bound=_error](1, 0, abs_bits=8, max_evaluations=5)
    with assert_raises(contains="breakpoints"):
        _ = integrate[_fail, analytic_bound=_error](0, 1, abs_bits=8, max_evaluations=10, breakpoints=[1])
    with assert_raises(contains="nonnegative"):
        _ = integrate[_fail, analytic_bound=_invalid](0, 1, abs_bits=8, max_evaluations=5)
    with assert_raises(contains="proof failed"):
        _ = integrate[_fail, _zero, analytic_bound=_error](0, 1, abs_bits=8, max_evaluations=5)
    with assert_raises(contains="unexpected real callback"):
        _ = integrate[_fail, analytic_bound=_unit](0, 1, abs_bits=8, max_evaluations=5)


def _loose(x: Ball, /, *, context: BallContext) raises -> Ball:
    if x.upper_rational() - x.lower_rational() >= Rational(1, 16):
        return Ball.from_interval(0, 2, precision=context.precision().value())
    return _one(x, context=context)


def _after_retry(z: ComplexBall, /, *, context: BallContext) raises -> Optional[Rational]:
    if context.precision().value() < 16:
        return None
    return Rational(1)


def test_retry_resets_probe_spacing_with_initial_cuts() raises:
    var r = integrate[_loose, analytic_bound=_after_retry](
        0, 1, abs_bits=10, max_evaluations=20, context=BallContext(8, max_precision=16),
        breakpoints=[Rational(1, 2)],
    )
    _check(r, 1, 10, 20)
    assert_true(r.stop() == IntegralStop.goal_met)
    assert_equal(r.precision(), 16)
    assert_equal(r.evaluations(), 20)


def _last_misses(x: Ball, /, *, context: BallContext) raises -> Ball:
    if x.lower_rational() > Rational(9, 20) and x.upper_rational() < Rational(1, 2):
        return Ball.indeterminate()
    return _one(x, context=context)


def test_exact_fit_and_failed_last_node() raises:
    var fit = integrate[_loose, analytic_bound=_unit](0, 1, abs_bits=8, max_evaluations=5)
    _check(fit, 1, 8, 5)
    assert_true(fit.stop() == IntegralStop.goal_met)
    for budget in [5, 6, 7]:
        var result = integrate[_last_misses, analytic_bound=_unit](
            0, 1, abs_bits=8, max_evaluations=budget, breakpoints=[Rational(1, 2)],
        )
        if budget == 6:
            assert_true(result.stop() == IntegralStop.evaluation_limit and not result.enclosure())
            assert_equal(result.evaluations(), budget)
            var lo, hi = result.unresolved_panel().value()
            assert_true(lo == 0 and hi == Rational(1, 2))
        else:
            _check(result, 1, 8, budget)
            assert_true(result.stop() == IntegralStop.goal_met)


def _exp(x: Ball, /, *, context: BallContext) raises -> Ball:
    return ball.exp(x, context=context)


def _exp_bound(z: ComplexBall, /, *, context: BallContext) raises -> Optional[Rational]:
    var right = Ball(z.real().upper_rational(), precision=context.precision())
    return ball.exp(right, context=context).upper_rational()


def _loose_exp(z: ComplexBall, /, *, context: BallContext) raises -> Optional[Rational]:
    return _exp_bound(z, context=context).value() * Rational(Integer(1) << 110)


def _power(x: Ball, /, *, context: BallContext) raises -> Ball:
    return ball.pow_int(x, 48, context=context)


def _power_fourth(x: Ball, /, *, context: BallContext) raises -> Ball:
    return ball.multiply(48 * 47 * 46 * 45, ball.pow_int(x, 44, context=context), context=context)


def _power_limit(z: ComplexBall, /, *, context: BallContext) raises -> Optional[Rational]:
    var m = z.real().magnitude_upper().to_rational_exact() + z.imag().magnitude_upper().to_rational_exact()
    return m ** 48 + Rational(Integer(1) << 110)


def test_recovered_order_competes_with_simpson_at_low_accuracy() raises:
    var exact = ball.subtract(ball.euler_e_ball(192), 1, context=BallContext(192))
    for cap in [27, 28]:
        var r = integrate[_exp, _exp, analytic_bound=_loose_exp](0, 1, abs_bits=8, max_evaluations=cap)
        assert_true(ball.contains_ball(r.enclosure().value(), exact))
        assert_true(r.stop() == IntegralStop.goal_met)
        # Two proofs, one shared derivative/range call and three points.
        assert_equal(r.evaluations(), 6)
    var refined = integrate[_exp, _exp, analytic_bound=_loose_exp](0, 1, abs_bits=16, max_evaluations=33)
    assert_true(ball.contains_ball(refined.enclosure().value(), exact))
    assert_true(refined.stop() == IntegralStop.goal_met)
    assert_equal(refined.evaluations(), 10)
    # Small values on [0, 1] can still have large fourth derivatives.
    for cap in [27, 28]:
        var steep = integrate[_power, _power_fourth, analytic_bound=_power_limit](
            0, 1, abs_bits=12, max_evaluations=cap,
        )
        _check(steep, Rational(1, 49), 12, cap)
        assert_true(steep.stop() == IntegralStop.goal_met)
        # Distinct callbacks still need a separate range reserve.
        assert_equal(steep.evaluations(), cap - 1)


def _exp_last_unknown(x: Ball, /, *, context: BallContext) raises -> Ball:
    if x.lower_rational() > Rational(199, 100):
        return Ball.indeterminate()
    return _exp(x, context=context)


def _zero_partial[endpoint: Bool](x: Ball, /, *, context: BallContext) raises -> Ball:
    comptime if endpoint:
        if x.lower_rational() == 1:
            return Ball.indeterminate()
    else:
        if x.upper_rational() - x.lower_rational() >= 1:
            return Ball.indeterminate()
    return _zero(x, context=context)


def test_shared_probe_handles_failed_endpoint_and_missing_range() raises:
    # Both the integrand and its fourth derivative vanish. An unknown
    # Simpson endpoint needs no new range call after the shared probe.
    var endpoint = integrate[_zero_partial[True], _zero_partial[True], analytic_bound=_power_limit](
        0, 1, abs_bits=12, max_evaluations=27,
    )
    _check(endpoint, 0, 12, 27)
    assert_equal(endpoint.evaluations(), 6)
    assert_true(endpoint.stop() == IntegralStop.goal_met)
    # A failed interval evaluation still leaves the full node budget.
    var wide = integrate[_zero_partial[False], _zero_partial[False], analytic_bound=_power_limit](
        0, 1, abs_bits=12, max_evaluations=27,
    )
    _check(wide, 0, 12, 27)
    assert_equal(wide.evaluations(), 27)
    assert_true(wide.stop() == IntegralStop.goal_met)


def test_shared_probe_preserves_range_after_final_gauss_node_fails() raises:
    # The 24th node fails after two proofs and one interval evaluation.
    # With no calls left, the saved image must still be scaled by width 2.
    var r = integrate[_exp_last_unknown, _exp_last_unknown, analytic_bound=_loose_exp](
        0, 2, abs_bits=20, max_evaluations=27,
    )
    var control = integrate[_exp_last_unknown](0, 2, abs_bits=20, max_evaluations=1)
    assert_equal(r.evaluations(), 27)
    assert_true(r.stop() == IntegralStop.evaluation_limit and not r.unresolved_panel())
    var actual = r.enclosure().value()
    var expected = control.enclosure().value()
    assert_true(actual.lower_rational() == expected.lower_rational())
    assert_true(actual.upper_rational() == expected.upper_rational())


def _only_small(z: ComplexBall, /, *, context: BallContext) raises -> Optional[Rational]:
    if z.imag().upper_rational() > 1:
        return None
    return Rational(1)


def _last_unknown(x: Ball, /, *, context: BallContext) raises -> Ball:
    if x.lower_rational() > Rational(9, 10):
        return Ball.indeterminate()
    return _one(x, context=context)


def test_alternate_root_order_respects_budget_and_uses_a_fresh_proof() raises:
    # The first screen needs 32 nodes. The larger box needs only 24.
    var reference = ball.subtract(ball.euler_e_ball(192), 1, context=BallContext(192))
    for budget in [25, 26, 27, 32, 33]:
        var r = integrate[_exp, analytic_bound=_exp_bound](0, 1, abs_bits=112, max_evaluations=budget)
        assert_true(ball.contains_ball(r.enclosure().value(), reference))
        assert_true(r.evaluations() <= budget)
        assert_equal(r.stop() == IntegralStop.goal_met, budget >= 27)
        if budget == 27 or budget == 32:
            assert_equal(r.evaluations(), 26)
        if budget == 33:
            assert_equal(r.evaluations(), 33)
    var refused = integrate[_one, _zero, analytic_bound=_only_small](0, 1, abs_bits=12, max_evaluations=7)
    _check(refused, 1, 12, 7)
    assert_equal(refused.evaluations(), 6)


def test_extra_attempts_leave_a_range_call_for_a_failed_last_node() raises:
    # The last Simpson endpoint can fail after the cost probe.
    var failed = integrate[_last_unknown, _zero, analytic_bound=_power_limit](
        0, 1, abs_bits=12, max_evaluations=28,
    )
    _check(failed, 1, 12, 28)
    assert_true(failed.stop() == IntegralStop.goal_met)
    assert_equal(failed.evaluations(), 7)
    for budget in [6, 7]:
        var r = integrate[_last_unknown, analytic_bound=_unit](0, 1, abs_bits=12, max_evaluations=budget)
        assert_true(r.enclosure())
        _check(r, 1, 12, budget)
        assert_true(r.stop() == IntegralStop.goal_met)
        assert_equal(r.evaluations(), 2 if budget == 6 else 7)
    # The width allowance enables four nodes on the last piece. At
    # exactly 20 calls a failed fourth node would leave no range call.
    for budget in [20, 21]:
        var r = integrate[_last_unknown, analytic_bound=_unit](
            0, 1, abs_bits=10, max_evaluations=budget,
            breakpoints=[Rational(1, 128), Rational(2, 128), Rational(3, 128)],
        )
        _check(r, 1, 10, budget)
        assert_true(r.stop() == IntegralStop.goal_met)
        assert_equal(r.evaluations(), 17 if budget == 20 else 21)


def test_unequal_panels_preserve_later_fallbacks() raises:
    var exact = ball.subtract(ball.euler_e_ball(192), 1, context=BallContext(192))
    # A narrower allowance on the first tiny interval would spend too
    # much of the shared budget before reaching the large one.
    var small_first = integrate[_exp, analytic_bound=_exp_bound](
        0, 1, abs_bits=64, max_evaluations=41, breakpoints=[Rational(1, 128)],
    )
    # A cheaper first panel can also make a later Gauss attempt affordable
    # at the expense of the final Simpson panel. Check the whole result.
    var large_first = integrate[_exp, _exp, analytic_bound=_exp_bound](
        0, 1, abs_bits=40, max_evaluations=41,
        breakpoints=[Rational(125, 128), Rational(126, 128), Rational(127, 128)],
    )
    for r in [small_first, large_first]:
        assert_true(r.stop() == IntegralStop.goal_met)
        assert_true(r.evaluations() <= 41)
        assert_true(ball.contains_ball(r.enclosure().value(), exact))


def test_initial_width_and_simpson_reserve_recover_tight_goals() raises:
    var exact = ball.subtract(ball.euler_e_ball(192), 1, context=BallContext(192))
    # The last, widest piece can use the same four-node order as the
    # others. The depth allowance alone would ask for eight nodes there.
    var wide = integrate[_exp, analytic_bound=_exp_bound](
        0, 1, abs_bits=8, max_evaluations=21,
        breakpoints=[Rational(1, 128), Rational(2, 128), Rational(3, 128)],
    )
    assert_true(wide.stop() == IntegralStop.goal_met)
    assert_equal(wide.evaluations(), 20)
    assert_true(ball.contains_ball(wide.enclosure().value(), exact))
    # At exactly four calls per piece, two Simpson panels can share
    # their endpoint. A first Gauss attempt would leave only three calls.
    var smooth = integrate[_exp, _exp, analytic_bound=_exp_bound](
        0, 1, abs_bits=8, max_evaluations=8, breakpoints=[Rational(1, 128)],
    )
    assert_true(smooth.stop() == IntegralStop.goal_met)
    assert_equal(smooth.evaluations(), 7)
    assert_true(ball.contains_ball(smooth.enclosure().value(), exact))


def _inverse_square(x: Ball, /, *, context: BallContext) raises -> Ball:
    return ball.divide(1, ball.square(x, context=context), context=context)


def _inverse_fourth(x: Ball, /, *, context: BallContext) raises -> Ball:
    return ball.divide(120, ball.pow_int(x, 6, context=context), context=context)


def _inverse_limit(z: ComplexBall, /, *, context: BallContext) raises -> Optional[Rational]:
    if not z.real().certainly_positive():
        return None
    return Rational(1) / (z.real().lower_rational() ** 2)


def test_protect_subdivision_while_a_child_has_no_bound() raises:
    var a = Rational(1, 256)
    var plain = integrate[_inverse_square, analytic_bound=_inverse_limit](
        a, 1, abs_bits=16, max_evaluations=40,
    )
    var smooth = integrate[_inverse_square, _inverse_fourth, analytic_bound=_inverse_limit](
        a, 1, abs_bits=8, max_evaluations=57,
    )
    _check(plain, 255, 16, 40)
    _check(smooth, 255, 8, 57)
    # Forcing every sibling to take the cheapest range loses this goal.
    var tight = integrate[_inverse_square, analytic_bound=_inverse_limit](
        a, 1, abs_bits=8, max_evaluations=97,
    )
    _check(tight, 255, 8, 97)
    assert_true(tight.stop() == IntegralStop.goal_met)


def test_initial_width_does_not_change_later_splits_near_a_pole() raises:
    # Reapplying the width allowance to descendants spent the last
    # calls on nodes before the whole domain could be enclosed.
    var r = integrate[_inverse_square, analytic_bound=_inverse_limit](
        Rational(1, 256), 1, abs_bits=16, max_evaluations=70, breakpoints=[Rational(1, 128)],
    )
    _check(r, 255, 16, 70)


def _fifth(x: Ball, /, *, context: BallContext) raises -> Ball:
    return ball.pow_int(x, 5, context=context)


def _fifth_limit(z: ComplexBall, /, *, context: BallContext) raises -> Optional[Rational]:
    var m = z.real().magnitude_upper().to_rational_exact() + z.imag().magnitude_upper().to_rational_exact()
    return m ** 5


def test_initial_grid_boundaries_and_unequal_cuts() raises:
    for goal in [40, 112, 116, 177, 179, 202]:
        var r = integrate[_fifth, analytic_bound=_fifth_limit](0, 1, abs_bits=goal, max_evaluations=128)
        _check(r, Rational(1, 6), goal, 128)
        assert_true(r.stop() == IntegralStop.goal_met)
    var split = integrate[_fifth, analytic_bound=_fifth_limit](
        -1, 1, abs_bits=80, max_evaluations=256, breakpoints=[Rational(-1, 3), Rational(1, 2)],
    )
    _check(split, 0, 80, 256)
    assert_true(split.stop() == IntegralStop.goal_met)
    var high = integrate[_one, analytic_bound=_unit](0, 1, abs_bits=384, max_evaluations=48)
    _check(high, 1, 384, 48)
    assert_true(high.stop() == IntegralStop.goal_met)


def _sqrt(x: Ball, /, *, context: BallContext) raises -> Ball:
    return ball.sqrt(x, context=context)


def _sqrt_bound(z: ComplexBall, /, *, context: BallContext) raises -> Optional[Rational]:
    # The principal branch is analytic in the open right half-plane.
    if not z.real().certainly_positive():
        return None
    var m = z.real().magnitude_upper().to_rational_exact() + z.imag().magnitude_upper().to_rational_exact()
    return m + 1


def test_refused_root_box_can_certify_smaller_panels() raises:
    for budget in [2, 256, 2048]:
        var r = integrate[_sqrt, analytic_bound=_sqrt_bound](0, 1, abs_bits=80, max_evaluations=budget)
        _check(r, Rational(2, 3), 80, budget)
        if budget == 2048:
            assert_true(r.stop() == IntegralStop.goal_met)
        elif budget == 2:
            assert_true(r.stop() == IntegralStop.evaluation_limit)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
