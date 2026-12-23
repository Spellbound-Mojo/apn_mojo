"""Whole-interval certificates, exact oracles, shared samples and budget stops."""

from std.testing import TestSuite, assert_equal, assert_raises, assert_true
from apn_mojo import Ball, BallContext, Integer, Rational, ball
from apn_mojo.calculus import IntegralResult, IntegralStop, integrate
from apn_mojo.calculus._evaluation import _Work
from apn_mojo.calculus.integration import _Samples


def _zero(x: Ball, /, *, context: BallContext) raises -> Ball:
    return Ball(0, precision=context.precision())


def _one(x: Ball, /, *, context: BallContext) raises -> Ball:
    return Ball(1, precision=context.precision())


def _third(x: Ball, /, *, context: BallContext) raises -> Ball:
    assert_equal(x.precision(), context.precision().value())
    return Ball(Rational(1, 3), precision=context.precision())


def _linear(x: Ball, /, *, context: BallContext) raises -> Ball:
    return x


def _square(x: Ball, /, *, context: BallContext) raises -> Ball:
    return ball.square(x, context=context)


def _cube(x: Ball, /, *, context: BallContext) raises -> Ball:
    return ball.pow_int(x, 3, context=context)


def _quartic(x: Ball, /, *, context: BallContext) raises -> Ball:
    return ball.pow_int(x, 4, context=context)


def _twenty_four(x: Ball, /, *, context: BallContext) raises -> Ball:
    return Ball(24, precision=context.precision())


def _fifth(x: Ball, /, *, context: BallContext) raises -> Ball:
    return ball.pow_int(x, 5, context=context)


def _fourth_of_fifth(x: Ball, /, *, context: BallContext) raises -> Ball:
    return ball.multiply(120, x, context=context)


def _exponential(x: Ball, /, *, context: BallContext) raises -> Ball:
    return ball.exp(x, context=context)


def _fail(x: Ball, /, *, context: BallContext) raises -> Ball:
    raise Error("failed integral callback")


def _missing(x: Ball, /, *, context: BallContext) raises -> Ball:
    return Ball.indeterminate()


def _small_only(x: Ball, /, *, context: BallContext) raises -> Ball:
    if x.radius() > Rational(1, 4):
        return Ball.unbounded()
    return _one(x, context=context)


def _small_zero(x: Ball, /, *, context: BallContext) raises -> Ball:
    if x.radius() > Rational(1, 4):
        return Ball.indeterminate()
    return _zero(x, context=context)


def _concentrated[thirds: Int](x: Ball, /, *, context: BallContext) raises -> Ball:
    # A loose but valid bound on the zero function's fourth derivative
    # forces all splits down the one path containing the selected point.
    if ball.contains(x, Rational(thirds, 3)):
        return Ball.from_interval(-1, 1, precision=context.precision().value())
    return _zero(x, context=context)


def _interval_only(x: Ball, /, *, context: BallContext) raises -> Ball:
    if x.is_exact():
        return Ball.indeterminate()
    return _one(x, context=context)


def _variable_quality(x: Ball, /, *, context: BallContext) raises -> Ball:
    # An enclosure of zero which is loose only on the right half.
    if x.upper_rational() <= Rational(1, 2) or x.radius() <= Rational(1, 8):
        return _zero(x, context=context)
    return Ball.from_interval(-1, 1)


def _slow_range(x: Ball, /, *, context: BallContext) raises -> Ball:
    # This valid enclosure of zero tightens only at the third subdivision.
    if x.radius() <= Rational(1, 16):
        return _zero(x, context=context)
    return Ball.from_interval(-1, 1)


def _failed_retry(x: Ball, /, *, context: BallContext) raises -> Ball:
    if x.precision() > 8:
        return Ball.indeterminate()
    return _third(x, context=context)


def _hidden(x: Ball, /, *, context: BallContext) raises -> Ball:
    var value = Ball(1)
    for i in range(5):
        var delta = ball.subtract(x, Rational(i, 4), context=context)
        value = ball.multiply(value, ball.square(delta, context=context), context=context)
    return value


def _hidden_fourth(x: Ball, /, *, context: BallContext) raises -> Ball:
    # On [0, 1] each linear factor has magnitude <= 1. Differentiating
    # four times gives at most 10 * 9 * 8 * 7 products of six factors.
    return Ball.from_interval(-5040, 5040)


def _check(result: IntegralResult, value: Rational, bits: Int) raises:
    assert_true(result.stop() == IntegralStop.goal_met)
    assert_true(not result.unresolved_panel())
    var bound = result.enclosure().value()
    assert_true(bound.is_finite() and ball.contains(bound, value))
    assert_true(bound.radius() <= Rational(1, Integer(1) << bits))


def test_zero_width_and_invalid_inputs() raises:
    var empty = integrate[_fail, _fail](2, 2, abs_bits=80, max_evaluations=1)
    _check(empty, 0, 80)
    assert_true(empty.enclosure().value().is_exact())
    assert_equal(empty.evaluations(), 0)
    assert_equal(empty.precision(), 0)
    with assert_raises(contains="ordered endpoints"):
        _ = integrate[_fail](2, 1, abs_bits=0, max_evaluations=10)
    with assert_raises(contains="nonnegative"):
        _ = integrate[_fail](0, 1, abs_bits=-1, max_evaluations=10)
    with assert_raises(contains="positive max_evaluations"):
        _ = integrate[_fail](0, 1, abs_bits=0, max_evaluations=0)
    with assert_raises(contains="exceeds max_precision"):
        _ = integrate[_fail](0, 1, abs_bits=1, max_evaluations=1, context=BallContext(8, max_precision=4))
    with assert_raises(contains="failed integral callback"):
        _ = integrate[_fail](0, 1, abs_bits=10, max_evaluations=1)
    with assert_raises(contains="failed integral callback"):
        _ = integrate[_one, _fail](0, 1, abs_bits=10, max_evaluations=4)


def test_exact_coordinates_and_polynomials_through_degree_four() raises:
    # The argument ball reaches past [0, 1/3]. The integration width must stay exact.
    var q = Rational(1, 3)
    _check(integrate[_one](Integer(0), q, abs_bits=80, max_evaluations=1), q, 80)
    _check(integrate[_linear, _zero](0, q, abs_bits=60, max_evaluations=4), Rational(1, 18), 60)
    _check(integrate[_square, _zero](-1, 2, abs_bits=60, max_evaluations=4), 3, 60)
    _check(integrate[_cube, _zero](-100, 100, abs_bits=60, max_evaluations=4), 0, 60)
    _check(integrate[_quartic, _twenty_four](0, 1, abs_bits=60, max_evaluations=4), Rational(1, 5), 60)


def test_range_rule_preserves_complete_parent_on_every_interruption() raises:
    for budget in range(1, 17):
        var result = integrate[_linear](0, 1, abs_bits=4, max_evaluations=budget)
        assert_equal(result.evaluations(), min(15, budget))
        var area = result.enclosure().value()
        assert_true(ball.contains(area, Rational(1, 2)))
        assert_true(not result.unresolved_panel())
        if budget < 15:
            assert_true(result.stop() == IntegralStop.evaluation_limit)
            assert_true(area.accuracy_bits() < 4)
        else:
            _check(result, Rational(1, 2), 4)
        if budget == 2:
            assert_true(area.radius() == Rational(1, 2))


def test_shared_simpson_samples_and_interrupted_splits() raises:
    # The initial rule costs four calls. Two new midpoints and two new
    # derivative enclosures suffice for the first pair of children.
    for budget in range(4, 9):
        var result = integrate[_fifth, _fourth_of_fifth](0, 1, abs_bits=10, max_evaluations=budget)
        assert_equal(result.evaluations(), budget)
        assert_true(ball.contains(result.enclosure().value(), Rational(1, 6)))
        if budget == 8:
            _check(result, Rational(1, 6), 10)
        else:
            assert_true(result.stop() == IntegralStop.evaluation_limit)
            assert_true(result.enclosure().value().radius() < Rational(1, 40))


def test_sample_pages_distinguish_missing_from_cached_nonfinite() raises:
    var work = _Work(48, 2, None)
    var samples = _Samples()
    var index = 3 * _Samples.page_size + 17
    assert_true(samples.missing(index))
    assert_equal(len(samples.pages), 0)
    assert_true(not samples.point[_missing](index, 1, work).is_finite())
    assert_true(not samples.missing(index))
    assert_true(samples.missing(index - 1) and samples.missing(0))
    assert_equal(len(samples.pages[1].values), 0)
    assert_equal(len(samples.pages[3].values), 1)
    assert_true(not samples.point[_missing](0, 0, work).is_finite())
    assert_true(not samples.point[_missing](index, 1, work).is_finite())
    assert_equal(work.calls, 2)


def test_sample_ranks_survive_delayed_endpoints() raises:
    # Populate one word backwards, including the high bit. Late endpoints
    # move already cached multiword values but must never reevaluate them.
    var n = _Samples.page_size
    var work = _Work(128, n, None)
    var samples = _Samples()
    for i in range(n):
        var slot = n - 1 - i
        var point = Rational(slot + 1, 67)
        _ = samples.point[_linear](slot, point, work)
    for slot in range(n):
        var point = Rational(slot + 1, 67)
        assert_true(not samples.missing(slot))
        assert_true(ball.contains(samples.point[_linear](slot, point, work), point))
    assert_equal(work.calls, n)


def test_range_parent_shares_new_endpoints_between_simpson_children() raises:
    # The parent needs two calls and leaves no cached values. The left
    # child uses four, then the right reuses the shared endpoint.
    for budget in [8, 9]:
        var result = integrate[_linear, _small_zero](0, 1, abs_bits=40, max_evaluations=budget)
        assert_equal(result.evaluations(), budget)
        assert_true(ball.contains(result.enclosure().value(), Rational(1, 2)))
        assert_equal(result.stop() == IntegralStop.goal_met, budget == 9)


def test_page_crossings_with_interrupted_splits() raises:
    # A complete split adds two points and two derivative calls. Interrupt
    # on both sides of the first two page boundaries.
    for boundary in [2 * _Samples.page_size, 4 * _Samples.page_size]:
        for budget in range(boundary - 4, boundary + 5):
            var result = integrate[_fifth, _fourth_of_fifth](0, 1, abs_bits=64, max_evaluations=budget)
            assert_equal(result.evaluations(), budget)
            assert_true(result.stop() == IntegralStop.evaluation_limit)
            assert_true(ball.contains(result.enclosure().value(), Rational(1, 6)))


def test_deep_inherited_endpoints_and_alternating_sides() raises:
    # The uncertainty after d splits is 2**(-5*d)/2880. The first depth
    # reaching 1536 bits is 305, requiring 306 leaves and 4 calls per leaf.
    comptime for thirds in range(4):
        var result = integrate[_zero, _concentrated[thirds]](
            0, 1, abs_bits=1536, max_evaluations=1224, context=BallContext(384, max_precision=384),
        )
        _check(result, 0, 1536)
        assert_equal(result.evaluations(), 1224)


def test_precision_retries_discard_point_values_even_on_short_budgets() raises:
    for budget in [12, 13, 24, 25, 36, 37, 40]:
        var result = integrate[_third, _zero](
            0, 1, abs_bits=48, max_evaluations=budget, context=BallContext(8, max_precision=64),
        )
        assert_equal(result.precision(), 8 << min(3, (budget - 1) // 12))
        assert_true(ball.contains(result.enclosure().value(), Rational(1, 3)))
        assert_equal(result.stop() == IntegralStop.goal_met, budget >= 37)


def test_choose_largest_radius_and_recover_missing_panels() raises:
    var adaptive = integrate[_variable_quality](0, 1, abs_bits=24, max_evaluations=5)
    _check(adaptive, 0, 24)
    assert_equal(adaptive.evaluations(), 5)
    var partial = integrate[_small_only](0, 1, abs_bits=30, max_evaluations=2)
    assert_true(partial.stop() == IntegralStop.evaluation_limit)
    assert_true(not partial.enclosure())
    var lo, hi = partial.unresolved_panel().value()
    assert_equal(lo, Rational(1, 2))
    assert_equal(hi, Rational(1))
    _check(integrate[_small_only](0, 1, abs_bits=30, max_evaluations=3), 1, 30)


def test_missing_panels_by_width_then_left_to_right() raises:
    for budget in [1, 3, 5, 7]:
        var result = integrate[_missing](0, 1, abs_bits=12, max_evaluations=budget)
        assert_true(not result.enclosure())
        assert_true(result.stop() == IntegralStop.evaluation_limit)
        var lo, hi = result.unresolved_panel().value()
        assert_equal(lo, Rational(0))
        assert_equal(hi, Rational(1, 1 if budget == 1 else (2 if budget == 3 else 4)))


def test_fallback_to_range_on_nonfinite_samples_or_short_budget() raises:
    var derivative = integrate[_one, _missing](0, 1, abs_bits=12, max_evaluations=4)
    _check(derivative, 1, 12)
    assert_equal(derivative.evaluations(), 2)
    var point = integrate[_interval_only, _zero](0, 1, abs_bits=12, max_evaluations=4)
    _check(point, 1, 12)
    assert_equal(point.evaluations(), 3)
    _check(integrate[_one, _fail](0, 1, abs_bits=12, max_evaluations=1), 1, 12)


def test_stalled_refinement_retries_and_respects_precision_cap() raises:
    var fixed = integrate[_third](0, 1, abs_bits=20, max_evaluations=30, context=BallContext(8, max_precision=8))
    assert_true(fixed.stop() == IntegralStop.precision_limit)
    assert_true(ball.contains(fixed.enclosure().value(), Rational(1, 3)))
    assert_equal(fixed.precision(), 8)
    var raised = integrate[_third, _zero](
        0, 1, abs_bits=20, max_evaluations=40, context=BallContext(8, max_precision=25),
    )
    _check(raised, Rational(1, 3), 20)
    assert_equal(raised.precision(), 25)
    assert_true(raised.evaluations() <= 40)


def test_flat_range_can_need_several_subdivisions() raises:
    for limit in [32, 96]:
        var result = integrate[_slow_range](
            0, 1, abs_bits=10, max_evaluations=15, context=BallContext(32, max_precision=limit),
        )
        _check(result, 0, 10)
        assert_equal(result.precision(), 32)
        assert_equal(result.evaluations(), 15)


def test_incomplete_precision_retry_keeps_previous_certificate() raises:
    var result = integrate[_failed_retry](0, 1, abs_bits=24, max_evaluations=9, context=BallContext(8))
    assert_true(result.stop() == IntegralStop.evaluation_limit)
    assert_equal(result.precision(), 16)
    assert_true(ball.contains(result.enclosure().value(), Rational(1, 3)))
    assert_true(not result.unresolved_panel())


def test_different_signs_and_exact_rational_antiderivative() raises:
    for i in range(-5, 6):
        var lo = Rational(i, 3)
        var hi = lo + Rational(7, 5)
        var exact = (hi ** 6 - lo ** 6) / 6
        for calls in [1, 3, 4, 5, 7, 8, 11, 24, 63]:
            var result = integrate[_fifth, _fourth_of_fifth](lo, hi, abs_bits=30, max_evaluations=calls)
            assert_true(result.evaluations() <= calls)
            var area = result.enclosure().value()
            assert_true(ball.contains(area, exact))
            assert_equal(result.stop() == IntegralStop.goal_met, area.accuracy_bits() >= 30)


def test_agreeing_simpson_estimates_can_hide_positive_area() raises:
    # All five point samples vanish. Exact integration of the expanded
    # polynomial gives 5/1419264. Only the remainder covers this value.
    var result = integrate[_hidden, _hidden_fourth](0, 1, abs_bits=25, max_evaluations=8)
    assert_true(result.stop() == IntegralStop.evaluation_limit)
    assert_true(ball.contains(result.enclosure().value(), Rational(5, 1419264)))


def test_exponential_against_rational_series() raises:
    var term = Rational(1)
    var lower = Rational(0)
    for k in range(1, 41):
        term = term / Rational(k)
        lower = lower + term
    var upper = lower + term / 40
    var result = integrate[_exponential, _exponential](0, 1, abs_bits=40, max_evaluations=512)
    var area = result.enclosure().value()
    assert_true(result.stop() == IntegralStop.goal_met)
    assert_true(area.lower_rational() <= lower and upper <= area.upper_rational())
    assert_true(area.radius() <= Rational(1, Integer(1) << 40))
    assert_true(result.evaluations() <= 512)


def _kink(x: Ball, /, *, context: BallContext) raises -> Ball:
    return ball.abs(ball.subtract(x, Rational(1, 3), context=context), context=context)


def test_breakpoints_validate_before_sampling() raises:
    for cut in [Rational(-1), Rational(0), Rational(1), Rational(2)]:
        with assert_raises(contains="strictly increasing"):
            _ = integrate[_fail](0, 1, abs_bits=12, max_evaluations=8, breakpoints=[cut])
    for cut in [Rational(1, 3), Rational(1, 2)]:
        with assert_raises(contains="strictly increasing"):
            _ = integrate[_fail, _fail](
                0, 1, abs_bits=16, max_evaluations=8, breakpoints=[Rational(1, 2), cut],
            )
    with assert_raises(contains="strictly increasing"):
        _ = integrate[_fail](0, 0, abs_bits=1, max_evaluations=1, breakpoints=[Rational(0)])
    _check(integrate[_fail](0, 0, abs_bits=24, max_evaluations=1, breakpoints=[]), 0, 24)


def test_exact_breakpoints_share_one_budget_and_endpoint() raises:
    # Each linear piece has a zero fourth derivative, including the
    # one-sided limits. Only the function value is shared at the kink.
    var cuts: List[Rational] = [Rational(1, 3)]
    var result = integrate[_kink, _zero](0, 1, abs_bits=60, max_evaluations=7, breakpoints=cuts)
    _check(result, Rational(5, 18), 60)
    assert_equal(result.evaluations(), 7)
    for budget in range(2, 7):
        var early = integrate[_kink, _zero](0, 1, abs_bits=60, max_evaluations=budget, breakpoints=cuts)
        assert_true(early.stop() == IntegralStop.evaluation_limit)
        assert_equal(early.evaluations(), budget)
        assert_true(ball.contains(early.enclosure().value(), Rational(5, 18)))
    assert_equal(cuts[0], Rational(1, 3))


def test_breakpoint_gap_is_the_first_unevaluated_piece() raises:
    var cuts: List[Rational] = [Rational(1, 7), Rational(2, 7), Rational(4, 7), Rational(5, 7)]
    for budget in range(1, 5):
        var result = integrate[_one](0, 1, abs_bits=32, max_evaluations=budget, breakpoints=cuts)
        assert_true(not result.enclosure() and result.stop() == IntegralStop.evaluation_limit)
        assert_equal(result.evaluations(), budget)
        var lo, hi = result.unresolved_panel().value()
        assert_equal(lo, cuts[budget - 1])
        assert_equal(hi, cuts[budget] if budget < 4 else Rational(1))
    _check(integrate[_one](0, 1, abs_bits=32, max_evaluations=5, breakpoints=cuts), 1, 32)


def _quarter_only(x: Ball, /, *, context: BallContext) raises -> Ball:
    if x.radius() > Rational(1, 8):
        return Ball.indeterminate()
    return _one(x, context=context)


def test_unequal_pieces_refine_the_widest_gap_first() raises:
    # The middle and last pieces both start unresolved. The middle
    # piece is deeper in the tree but wider, so it must be split first.
    var cuts: List[Rational] = [Rational(1, 16), Rational(9, 16)]
    var partial = integrate[_quarter_only](0, 1, abs_bits=24, max_evaluations=5, breakpoints=cuts)
    var lo, hi = partial.unresolved_panel().value()
    assert_equal(lo, Rational(9, 16))
    assert_equal(hi, Rational(1))
    var result = integrate[_quarter_only](0, 1, abs_bits=24, max_evaluations=7, breakpoints=cuts)
    _check(result, 1, 24)
    assert_equal(result.evaluations(), 7)


def _tent(x: Ball, /, *, context: BallContext) raises -> Ball:
    var d = ball.abs(ball.subtract(x, Rational(1, 2), context=context), context=context)
    return ball.maximum(0, ball.fma(-200, d, 1, context=context), context=context)


def test_breakpoints_expose_a_narrow_triangular_peak() raises:
    var result = integrate[_tent, _zero](
        0, 1, breakpoints=[Rational(99, 200), Rational(1, 2), Rational(101, 200)],
        abs_bits=64, max_evaluations=13,
    )
    _check(result, Rational(1, 200), 64)
    assert_equal(result.evaluations(), 13)


def test_many_breakpoints_preserve_samples_across_pages_and_subdivision() raises:
    var cuts = List[Rational]()
    for i in range(1, 70):
        cuts.append(Rational(i, 71))
    var exact = integrate[_linear, _zero](0, 1, abs_bits=48, max_evaluations=211, breakpoints=cuts)
    _check(exact, Rational(1, 2), 48)
    assert_equal(exact.evaluations(), 211)
    var refined = integrate[_fifth, _fourth_of_fifth](
        0, 1, abs_bits=36, max_evaluations=2048, breakpoints=cuts,
    )
    _check(refined, Rational(1, 6), 36)
    assert_true(refined.evaluations() > 211)


def test_breakpoint_retries_and_user_exceptions() raises:
    var cuts: List[Rational] = [Rational(1, 3), Rational(1, 2)]
    var result = integrate[_third, _zero](
        0, 1, abs_bits=40, max_evaluations=256, context=BallContext(8, max_precision=64), breakpoints=cuts,
    )
    _check(result, Rational(1, 3), 40)
    assert_true(result.precision() == 64)
    with assert_raises(contains="failed integral callback"):
        _ = integrate[_fail](0, 1, abs_bits=32, max_evaluations=100, breakpoints=cuts)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
