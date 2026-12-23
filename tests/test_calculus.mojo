"""Root certificates checked with exact arithmetic and adversarial enclosures."""

from std.testing import TestSuite, assert_equal, assert_raises, assert_true
from apn_mojo import Ball, BallContext, Integer, Rational, ball
from apn_mojo.calculus import RootEvidence, RootResult, RootStop, bracket_root


def _square(x: Ball, /, *, context: BallContext) raises -> Ball:
    return ball.square(x, context=context)


def _residual(x: Ball, /, *, context: BallContext) raises -> Ball:
    return ball.subtract(_square(x, context=context), 2, context=context)


def _slope(x: Ball, /, *, context: BallContext) raises -> Ball:
    return ball.multiply(2, x, context=context)


def _third(x: Ball, /, *, context: BallContext) raises -> Ball:
    return ball.subtract(ball.multiply(3, x, context=context), 1, context=context)


def _blurred_third(x: Ball, /, *, context: BallContext) raises -> Ball:
    # Hide both padded Newton endpoints at a 12-bit goal. The next
    # bisection can still prove the goal using slightly wider quarters.
    var y = _third(x, context=context)
    if (y.certainly_positive() or y.certainly_negative()) and abs(y.midpoint_rational()) < Rational(7, 32768):
        return Ball.indeterminate()
    return y


def _three(x: Ball, /, *, context: BallContext) raises -> Ball:
    return Ball(3, precision=context.precision())


def _two(x: Ball, /, *, context: BallContext) raises -> Ball:
    return Ball(2, precision=context.precision())


def _one(x: Ball, /, *, context: BallContext) raises -> Ball:
    return Ball(1, precision=context.precision())


def _missing_slope(x: Ball, /, *, context: BallContext) raises -> Ball:
    return Ball.indeterminate()


def _first_slope_only(x: Ball, /, *, context: BallContext) raises -> Ball:
    if x.lower_rational() > 1:
        return Ball.unbounded()
    return _slope(x, context=context)


def _loose_slope(x: Ball, /, *, context: BallContext) raises -> Ball:
    # Encloses 2x on [1, 2]. The first image gives no gain over bisection.
    return Ball.from_interval(Rational(1, 8), 32, precision=context.precision().value())


def _pole(x: Ball, /, *, context: BallContext) raises -> Ball:
    return ball.divide(1, x, context=context)


def _wide(x: Ball, /, *, context: BallContext) raises -> Ball:
    # An enclosure of the zero function which never resolves a sign.
    return Ball.from_interval(-1, 1, precision=context.precision().value())


def _uncertain_left(x: Ball, /, *, context: BallContext) raises -> Ball:
    if x.is_exact() and x.midpoint().is_zero():
        return _wide(x, context=context)
    return ball.subtract(x, 1, context=context)


def _three_roots(x: Ball, /, *, context: BallContext) raises -> Ball:
    # Hide the exact midpoint zero, leaving two tied outer brackets.
    if x.is_exact() and x.midpoint().is_zero():
        return _wide(x, context=context)
    var y = ball.subtract(_square(x, context=context), Rational(9, 16), context=context)
    return ball.multiply(x, y, context=context)


def _three_slopes(x: Ball, /, *, context: BallContext) raises -> Ball:
    var y = ball.multiply(3, _square(x, context=context), context=context)
    return ball.subtract(y, Rational(9, 16), context=context)


def _interior_unknown(x: Ball, /, *, context: BallContext) raises -> Ball:
    # The identity on [-1, 1] with uninformative interior samples.
    if x.is_exact() and abs(x.midpoint_rational()) < 1:
        return Ball.unbounded()
    return x


def _threshold(x: Ball, /, *, context: BallContext) raises -> Ball:
    # Reveal the identity only at the last allowed precision.
    assert_equal(x.precision(), context.precision().value())
    assert_equal(context.max_precision().value(), 37)
    if x.precision() < 37:
        return _wide(x, context=context)
    return x


def _blurred_center(x: Ball, /, *, context: BallContext) raises -> Ball:
    if x.precision() == 32 and x.is_exact() and abs(x.midpoint_rational()) < Rational(1, 2):
        return _wide(x, context=context)
    return x


def _fail(x: Ball, /, *, context: BallContext) raises -> Ball:
    raise Error("callback failed")


def _point(result: RootResult, q: Rational) raises:
    assert_true(result.evidence() == RootEvidence.point)
    assert_true(result.stop() == RootStop.goal_met)
    var lo, hi = result.bounds().value()
    assert_equal(lo, q)
    assert_equal(hi, q)


def test_exact_endpoints_midpoint_and_singleton() raises:
    var a = bracket_root[_square](Integer(0), 2, width_bits=90, max_evaluations=2)
    _point(a, 0)
    assert_equal(a.evaluations(), 2)
    assert_true(not a.unique_on_input())
    _point(bracket_root[_uncertain_left](0, 1, width_bits=20, max_evaluations=3), 1)
    _point(bracket_root[_slope](-1, 1, width_bits=20, max_evaluations=4), 0)
    var one = bracket_root[_square](0, 0, width_bits=20, max_evaluations=1)
    _point(one, 0)
    assert_true(one.unique_on_input())
    assert_equal(one.evaluations(), 1)


def test_exclusion_and_no_bracket_are_distinct() raises:
    for end in [2, 3]:
        var result = bracket_root[_residual](2, end, width_bits=0, max_evaluations=1)
        assert_true(result.evidence() == RootEvidence.excluded)
        assert_true(result.stop() == RootStop.excluded)
        assert_true(not result.bounds() and not result.unique_on_input())
    var even = bracket_root[_square](-1, 1, width_bits=0, max_evaluations=3)
    assert_true(even.evidence() == RootEvidence.unresolved)
    assert_true(even.stop() == RootStop.no_bracket)
    assert_true(not even.bounds())


def test_pole_invalidates_sign_change() raises:
    var result = bracket_root[_pole](-1, 1, width_bits=8, max_evaluations=20)
    assert_true(result.stop() == RootStop.domain_unresolved)
    assert_true(result.evidence() == RootEvidence.unresolved)
    assert_true(not result.bounds())
    assert_equal(result.evaluations(), 1)


def test_width_and_both_budget_limits() raises:
    var c = BallContext(24, max_precision=128)
    for budget in range(1, 87):
        var result = bracket_root[_residual](1, 2, width_bits=80, max_evaluations=budget, context=c)
        assert_equal(result.evaluations(), min(budget, 85))
        assert_equal(result.stop() == RootStop.goal_met, budget >= 85)
        if budget < 85:
            assert_true(result.stop() == RootStop.evaluation_limit)
        if budget < 3:
            assert_true(result.evidence() == RootEvidence.unresolved and not result.bounds())
            continue
        assert_true(result.evidence() == RootEvidence.bracket)
        var lo, hi = result.bounds().value()
        assert_true(lo * lo < 2 and hi * hi > 2)
        assert_equal(hi - lo <= Rational(1, Integer(1) << 80), budget >= 85)
        if budget >= 85:
            assert_equal(result.precision(), 96)
    var fixed = bracket_root[_residual](
        1, 2, width_bits=80, max_evaluations=100, context=BallContext(24, max_precision=24),
    )
    assert_true(fixed.stop() == RootStop.precision_limit)
    assert_true(fixed.evidence() == RootEvidence.bracket)
    var lo, hi = fixed.bounds().value()
    assert_true(lo * lo < 2 and hi * hi > 2)
    assert_equal(fixed.precision(), 24)


def test_uniqueness_requires_a_proof_on_the_original_interval() raises:
    for start in [-2, 1]:
        var result = bracket_root[_residual, _slope](start, start + 1, width_bits=16, max_evaluations=20)
        assert_true(result.unique_on_input())
        assert_equal(result.evaluations(), 20)
        var lo, hi = result.bounds().value()
        assert_true((lo * lo - 2) * (hi * hi - 2) < 0)
        assert_equal(hi - lo, Rational(1, 65536))
    var none_left = bracket_root[_residual, _fail](1, 2, width_bits=0, max_evaluations=3)
    assert_true(none_left.stop() == RootStop.goal_met)
    assert_true(not none_left.unique_on_input())
    var several = bracket_root[_three_roots, _three_slopes](
        -1, 1, width_bits=8, max_evaluations=20, context=BallContext(32, max_precision=32),
    )
    _point(several, Rational(-3, 4))
    assert_true(not several.unique_on_input())


def test_non_dyadic_midpoint_and_partial_quarter_steps() raises:
    var c = BallContext(48, max_precision=48)
    var end = Rational(2, 3)
    for budget in range(3, 7):
        var result = bracket_root[_third](0, end, width_bits=12, max_evaluations=budget, context=c)
        assert_equal(result.evaluations(), budget)
        assert_true(result.stop() == RootStop.evaluation_limit)
        var lo, hi = result.bounds().value()
        assert_equal(lo, Rational(1, 6) if budget >= 5 else Rational(0))
        assert_equal(hi, Rational(1, 2) if budget >= 6 else end)
    var final = bracket_root[_third](0, end, width_bits=16, max_evaluations=64, context=c)
    assert_true(final.stop() == RootStop.goal_met)
    var lo, hi = final.bounds().value()
    assert_true(3 * lo < 1 and 3 * hi > 1 and hi - lo <= Rational(1, 65536))


def test_symmetric_quarters_reuse_an_inconclusive_midpoint_until_stalled() raises:
    var result = bracket_root[_third](0, Rational(2, 3), width_bits=80, max_evaluations=164)
    assert_true(result.stop() == RootStop.goal_met)
    assert_equal(result.precision(), 96)
    # One range, two endpoints, one midpoint and 80 pairs of quarters.
    assert_equal(result.evaluations(), 164)
    var lo, hi = result.bounds().value()
    assert_true(3 * lo < 1 and 3 * hi > 1 and hi - lo <= Rational(1, Integer(1) << 80))

    # Two successful cuts at +/-1/2, then two inconclusive ones at +/-1/4.
    # Only a precision increase permits another midpoint evaluation.
    for budget in [8, 9]:
        var stalled = bracket_root[_blurred_center](-1, 1, width_bits=12, max_evaluations=budget)
        assert_equal(stalled.evaluations(), budget)
        if budget == 8:
            assert_true(stalled.stop() == RootStop.evaluation_limit)
            assert_equal(stalled.precision(), 32)
            var left, right = stalled.bounds().value()
            assert_equal(left, Rational(-1, 2))
            assert_equal(right, Rational(1, 2))
        else:
            assert_equal(stalled.precision(), 64)
            _point(stalled, 0)


def test_undecidable_signs_never_discard_a_half() raises:
    var c = BallContext(16, max_precision=32)
    var result = bracket_root[_interior_unknown](-1, 1, width_bits=10, max_evaluations=20, context=c)
    assert_true(result.stop() == RootStop.precision_limit)
    var lo, hi = result.bounds().value()
    assert_equal(lo, Rational(-1))
    assert_equal(hi, Rational(1))
    assert_equal(result.evaluations(), 7)
    for end in [0, 1]:
        var missing = bracket_root[_wide](0, end, width_bits=10, max_evaluations=20, context=c)
        assert_true(missing.stop() == RootStop.precision_limit and not missing.bounds())


def test_precision_retries_clamp_and_charge_actual_calls() raises:
    var c = BallContext(16, max_precision=37)
    for budget in range(1, 4):
        var result = bracket_root[_threshold](0, 0, width_bits=20, max_evaluations=budget, context=c)
        assert_equal(result.evaluations(), budget)
        assert_equal(result.precision(), min(16 << (budget - 1), 37))
        if budget < 3:
            assert_true(result.stop() == RootStop.evaluation_limit)
        else:
            _point(result, 0)
    var clamped = bracket_root[_threshold](
        0, 1, width_bits=100, max_evaluations=2, context=BallContext(max_precision=37),
    )
    _point(clamped, 0)
    assert_equal(clamped.precision(), 37)


def test_exact_width_boundary_and_large_goal() raises:
    # A huge goal with a small explicit precision budget should never require
    # allocating a denominator with a billion bits.
    var result = bracket_root[_residual](
        1, 2, width_bits=1_000_000_000, max_evaluations=3, context=BallContext(max_precision=32),
    )
    assert_true(result.stop() == RootStop.evaluation_limit)
    assert_true(result.evidence() == RootEvidence.bracket)
    assert_equal(result.precision(), 32)
    for numerator in [4, 5, 6]:
        var upper = Rational(1, 4) + Rational(numerator, 40)
        var at_limit = bracket_root[_third](Rational(1, 4), upper, width_bits=3, max_evaluations=3)
        assert_true(at_limit.evidence() == RootEvidence.bracket)
        assert_equal(at_limit.stop() == RootStop.goal_met, numerator <= 5)


def test_exact_reference_on_asymmetric_rational_intervals() raises:
    # Test every returned bracket against the independently known zero 1/3.
    var q = Rational(1, 3)
    for i in range(1, 13):
        var a = q - Rational(i, 13)
        var b = q + Rational(13 - i, 17)
        for goal in [0, 4, 17]:
            for budget in [3, 4, 9, 48]:
                var r = bracket_root[_third](
                    a, b, width_bits=goal, max_evaluations=budget, context=BallContext(40, max_precision=64),
                )
                assert_true(r.evaluations() <= budget)
                var lo, hi = r.bounds().value()
                assert_true(a <= lo and lo <= q and q <= hi and hi <= b)
                assert_equal(r.stop() == RootStop.goal_met, hi - lo <= Rational(1, Integer(1) << goal))
                if budget == 48:
                    assert_true(r.stop() == RootStop.goal_met)


def test_newton_preserves_both_orientations_at_every_budget() raises:
    for start in [-2, 1]:
        var full = bracket_root[_residual, _slope](
            start, start + 1, width_bits=128, max_evaluations=40, newton=True,
        )
        assert_true(full.stop() == RootStop.goal_met and full.unique_on_input())
        assert_true(full.evaluations() < 25)
        for budget in range(1, full.evaluations() + 1):
            var r = bracket_root[_residual, _slope](
                start, start + 1, width_bits=128, max_evaluations=budget, newton=True,
            )
            assert_equal(r.evaluations(), budget)
            assert_equal(r.unique_on_input(), budget >= 5)
            if budget < 3:
                assert_true(r.evidence() == RootEvidence.unresolved and not r.bounds())
                continue
            assert_true(r.evidence() == RootEvidence.bracket)
            var lo, hi = r.bounds().value()
            assert_true(start <= lo and lo < hi and hi <= start + 1)
            assert_true((lo * lo - 2) * (hi * hi - 2) < 0)
            assert_equal(hi - lo <= Rational(1, Integer(1) << 128), budget == full.evaluations())
            assert_equal(r.stop() == RootStop.evaluation_limit, budget < full.evaluations())


def test_newton_never_returns_unchecked_candidate_endpoints() raises:
    # The midpoint 1/3 remains ambiguous. Interrupt before each sign check.
    var end = Rational(2, 3)
    for budget in [5, 6, 7]:
        var r = bracket_root[_third, _three](0, end, width_bits=80, max_evaluations=budget, newton=True)
        assert_equal(r.evaluations(), budget)
        assert_true(r.unique_on_input() and r.evidence() == RootEvidence.bracket)
        var lo, hi = r.bounds().value()
        assert_true(3 * lo < 1 and 3 * hi > 1)
        assert_equal(lo == 0, budget == 5)
        assert_equal(hi == end, budget < 7)
        assert_equal(r.stop() == RootStop.goal_met, budget == 7)
        assert_equal(hi - lo <= Rational(1, Integer(1) << 80), budget == 7)
    for budget in [7, 40]:
        var r = bracket_root[_blurred_third, _three](0, end, width_bits=12, max_evaluations=budget, newton=True)
        var lo, hi = r.bounds().value()
        if budget == 7:
            assert_true(r.stop() == RootStop.evaluation_limit)
            assert_true(lo == 0 and hi == end)
        else:
            assert_true(r.stop() == RootStop.goal_met)
            assert_true(3 * lo < 1 and 3 * hi > 1 and hi - lo <= Rational(1, 4096))


def test_newton_fallback_keeps_only_original_uniqueness_proofs() raises:
    var touching = bracket_root[_residual, _slope](0, 2, width_bits=32, max_evaluations=37, newton=True)
    assert_true(touching.stop() == RootStop.goal_met and not touching.unique_on_input())
    var several = bracket_root[_three_roots, _three_slopes](
        -1, 1, width_bits=16, max_evaluations=24, newton=True,
    )
    _point(several, Rational(-3, 4))
    assert_true(not several.unique_on_input())
    var missing = bracket_root[_residual, _missing_slope](1, 2, width_bits=16, max_evaluations=20, newton=True)
    assert_true(missing.stop() == RootStop.goal_met and not missing.unique_on_input())
    assert_equal(missing.evaluations(), 20)
    var loose = bracket_root[_residual, _loose_slope](1, 2, width_bits=16, max_evaluations=20, newton=True)
    assert_true(loose.stop() == RootStop.goal_met and loose.unique_on_input())
    assert_equal(loose.evaluations(), 20)
    var later = bracket_root[_residual, _first_slope_only](
        1, 2, width_bits=16, max_evaluations=21, newton=True,
    )
    assert_true(later.stop() == RootStop.goal_met and later.unique_on_input())
    assert_equal(later.evaluations(), 21)
    var unknown = bracket_root[_interior_unknown, _one](
        -1, 1, width_bits=16, max_evaluations=12, context=BallContext(32, max_precision=32), newton=True,
    )
    assert_true(unknown.stop() == RootStop.precision_limit and unknown.unique_on_input())
    var lo, hi = unknown.bounds().value()
    assert_true(lo == -1 and hi == 1)


def test_newton_exact_roots_and_capped_precision() raises:
    var mid = bracket_root[_slope, _two](-1, 1, width_bits=12, max_evaluations=5, newton=True)
    _point(mid, 0)
    assert_true(mid.unique_on_input())
    var end = bracket_root[_slope, _two](0, 1, width_bits=12, max_evaluations=3, newton=True)
    _point(end, 0)
    assert_true(end.unique_on_input())
    var single = bracket_root[_slope, _fail](0, 0, width_bits=12, max_evaluations=2, newton=True)
    _point(single, 0)
    assert_true(single.unique_on_input())
    # An exact Newton image requires a point check and no goal-sized shift.
    var c = BallContext(max_precision=32)
    var exact = bracket_root[_slope, _two](
        -1, 2, width_bits=1_000_000_000, max_evaluations=6, context=c, newton=True,
    )
    _point(exact, 0)
    assert_equal(exact.evaluations(), 6)
    var limited = bracket_root[_residual, _slope](
        1, 2, width_bits=1_000_000_000, max_evaluations=100, context=c, newton=True,
    )
    assert_true(limited.stop() == RootStop.precision_limit and limited.unique_on_input())
    assert_equal(limited.precision(), 32)
    var lo, hi = limited.bounds().value()
    assert_true(lo * lo < 2 and hi * hi > 2)
    with assert_raises(contains="callback failed"):
        _ = bracket_root[_residual, _fail](1, 2, width_bits=12, max_evaluations=5, newton=True)


def test_invalid_budgets_and_callback_errors() raises:
    with assert_raises(contains="ordered endpoints"):
        _ = bracket_root[_fail](2, 1, width_bits=12, max_evaluations=10)
    with assert_raises(contains="nonnegative"):
        _ = bracket_root[_fail](1, 2, width_bits=-1, max_evaluations=10)
    with assert_raises(contains="nonnegative"):
        _ = bracket_root[_fail](1, 2, width_bits=Int.max, max_evaluations=10)
    with assert_raises(contains="positive max_evaluations"):
        _ = bracket_root[_fail](1, 2, width_bits=12, max_evaluations=0)
    with assert_raises(contains="exceeds max_precision"):
        _ = bracket_root[_fail](1, 2, width_bits=12, max_evaluations=5, context=BallContext(32, max_precision=16))
    with assert_raises(contains="callback failed"):
        _ = bracket_root[_fail](1, 2, width_bits=12, max_evaluations=5)
    with assert_raises(contains="callback failed"):
        _ = bracket_root[_residual, _fail](1, 2, width_bits=0, max_evaluations=4)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
