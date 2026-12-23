"""Adversarial checks for mixed certified integration panels."""

from std.testing import TestSuite, assert_equal, assert_raises, assert_true
from apn_mojo import Ball, BallContext, ComplexBall, Integer, Rational, ball
from apn_mojo.calculus import IntegralResult, IntegralStop, integrate
from apn_mojo.calculus._evaluation import _Work
from apn_mojo.calculus.integration import _Samples, _initial_cover, _integrate, _split
from cases import _inverse_fourth, _inverse_limit, _inverse_square, _sqrt, _sqrt_box, _sqrt_fourth
from checks import _exception, _fail, _negative, _one, _one_box, _reject, _unknown, _zero
from panels import _delayed
from probe import _exponential, _fifth, _fourth_of_fifth
from rule import Adaptive, RangeAdaptive
from worker import _fifth_limit


def _check(result: IntegralResult, exact: Rational, goal: Int, budget: Int) raises:
    var bound = result.enclosure().value()
    assert_true(result.evaluations() <= budget and ball.contains(bound, exact))
    assert_equal(result.stop() == IntegralStop.goal_met, bound.radius() <= Rational(1, Integer(1) << goal))
    if result.stop() == IntegralStop.evaluation_limit:
        assert_equal(result.evaluations(), budget)


def _unit(z: ComplexBall, /, *, context: BallContext) raises -> Optional[Rational]:
    return Rational(1)


def _left_only(x: Ball, /, *, context: BallContext) raises -> Ball:
    if x.upper_rational() > Rational(1, 2):
        return Ball.indeterminate()
    return _one(x, context=context)


def _third(x: Ball, /, *, context: BallContext) raises -> Ball:
    return Ball(Rational(1, 3), precision=context.precision())


def test_initial_certification_and_small_budgets() raises:
    for budget in range(1, 22):
        var rule = Adaptive[_fifth, _fourth_of_fifth, _fifth_limit](40)
        var result = _integrate(rule, 0, 1, 40, budget, None)
        _check(result, Rational(1, 6), 40, budget)
        assert_equal(rule.accepted, Int(budget >= 17))
        if budget < 5:
            assert_equal(rule.attempts, 0)
    var exact = Adaptive[_one, _fail, _one_box](8)
    _check(_integrate(exact, 0, 1, 8, 5, None), 1, 8, 5)
    assert_equal(exact.accepted, 1)


def test_pole_and_branch_cut_certify_after_subdivision() raises:
    var a = Rational(1, 256)
    var pole = Adaptive[_inverse_square, _inverse_fourth, _inverse_limit](80)
    var cut = Adaptive[_sqrt, _sqrt_fourth, _sqrt_box](80)
    var p = _integrate(pole, a, 1, 80, 512, None)
    var s = _integrate(cut, a, 1, 80, 512, None)
    _check(p, 255, 80, 512)
    _check(s, Rational(1365, 2048), 80, 512)
    assert_true(p.stop() == IntegralStop.goal_met and s.stop() == IntegralStop.goal_met)
    assert_true(pole.attempts > pole.accepted and pole.accepted > 1)
    assert_true(cut.attempts > cut.accepted and cut.accepted > 1)


def test_interrupted_subdivision_preserves_the_complete_parent() raises:
    var a = Rational(1, 256)
    # The first proof fails. Four real calls suffice for the root.
    var root = integrate[_sqrt, _sqrt_fourth](a, 1, abs_bits=40, max_evaluations=4)
    for budget in range(5, 151):
        var rule = Adaptive[_sqrt, _sqrt_fourth, _sqrt_box](40)
        var result = _integrate(rule, a, 1, 40, budget, None)
        _check(result, Rational(1365, 2048), 40, budget)
        assert_true(result.enclosure().value().radius() <= root.enclosure().value().radius())


def test_partial_gauss_sum_and_one_complete_child_leave_a_gap() raises:
    # Root spends five calls including failed real fallbacks. The left
    # child succeeds in five. The right needs a range call, then a
    # twelfth call would allow one more split of that missing half.
    for budget in [10, 11, 12]:
        var rule = Adaptive[_left_only, _unknown, _unit](8)
        var result = _integrate(rule, 0, 1, 8, budget, None)
        assert_equal(result.evaluations(), budget)
        assert_equal(rule.accepted, 1)
        assert_true(not result.enclosure() and result.stop() == IntegralStop.evaluation_limit)
        var lo, hi = result.unresolved_panel().value()
        assert_equal(lo, Rational(1, 2))
        assert_equal(hi, Rational(3, 4) if budget == 12 else Rational(1))


def test_backoff_and_recovery() raises:
    var skip = Adaptive[_exponential, _exponential, _reject](40)
    var eager = Adaptive[_exponential, _exponential, _reject, False](40)
    var standard = integrate[_exponential, _exponential](0, 1, abs_bits=40, max_evaluations=512)
    var x = _integrate(skip, 0, 1, 40, 512, None)
    var y = _integrate(eager, 0, 1, 40, 512, None)
    assert_true(x.enclosure().value().same_representation(standard.enclosure().value()))
    assert_true(y.enclosure().value().same_representation(standard.enclosure().value()))
    assert_equal(x.evaluations(), standard.evaluations() + skip.attempts)
    assert_equal(y.evaluations(), standard.evaluations() + eager.attempts)
    assert_true(skip.attempts < eager.attempts and skip.accepted == 0)
    var strip = Adaptive[_exponential, _exponential, _delayed](40)
    var mixed = _integrate(strip, 0, 1, 40, 128, None)
    assert_true(mixed.stop() == IntegralStop.goal_met)
    assert_true(strip.attempts >= strip.accepted + 3 and strip.accepted > 1)


def test_rounding_limited_panels_and_precision_retries() raises:
    var fixed = Adaptive[_third, _zero, _unit](20)
    var low = _integrate(fixed, 0, 1, 20, 512, BallContext(8, max_precision=8))
    _check(low, Rational(1, 3), 20, 512)
    assert_true(low.stop() == IntegralStop.precision_limit and fixed.accepted > 1)
    var retry = Adaptive[_third, _zero, _unit](20)
    var raised = _integrate(retry, 0, 1, 20, 512, BallContext(8, max_precision=64))
    _check(raised, Rational(1, 3), 20, 512)
    assert_true(raised.stop() == IntegralStop.goal_met and raised.precision() > 8)


def test_invalid_contracts_and_empty_intervals() raises:
    var throws = Adaptive[_fail, _fail, _exception](20)
    var empty = _integrate(throws, 1, 1, 20, 5, None)
    assert_equal(empty.evaluations(), 0)
    with assert_raises(contains="ordered endpoints"):
        _ = _integrate(throws, 1, 0, 20, 5, None)
    with assert_raises(contains="certificate failed"):
        _ = _integrate(throws, 0, 1, 20, 5, None)
    var bad = Adaptive[_one, _zero, _negative](20)
    with assert_raises(contains="nonnegative"):
        _ = _integrate(bad, 0, 1, 20, 5, None)


def test_range_fallback_uses_no_point_samples() raises:
    var rule = RangeAdaptive[_sqrt, _sqrt_box](40)
    var work = _Work(40, 128, None)
    var samples = _Samples()
    var tree = _initial_cover(Rational(0), Rational(1), rule, samples, work)
    assert_equal(work.calls, 2)  # Rejected box, then one interval call.
    assert_true(tree[0].area.is_finite())
    _split(tree, rule, samples, work)
    assert_equal(rule.attempts, 3)
    assert_equal(rule.accepted, 1)
    assert_equal(len(samples.pages), 0)


def test_sqrt_at_zero_without_a_fourth_derivative() raises:
    # Every leftmost box crosses the cut. The range rule must bound
    # that panel even when subdivision is interrupted on the right.
    for budget in [1, 2, 4, 5, 9, 18, 64, 255, 2048]:
        var rule = RangeAdaptive[_sqrt, _sqrt_box](80)
        var result = _integrate(rule, 0, 1, 80, budget, None)
        _check(result, Rational(2, 3), 80, budget)
        if budget == 2048:
            assert_true(result.stop() == IntegralStop.goal_met)
            assert_true(rule.attempts > rule.accepted and rule.accepted > 1)


def test_range_refusal_charges_only_probes_and_real_intervals() raises:
    for budget in [1, 3, 4, 5, 31, 127]:
        var rule = RangeAdaptive[_sqrt, _reject](40)
        var result = _integrate(rule, 0, 1, 40, budget, None)
        _check(result, Rational(2, 3), 40, budget)
        var real = integrate[_sqrt](0, 1, abs_bits=40, max_evaluations=budget - rule.attempts)
        assert_equal(rule.accepted, 0)
        assert_true(real.enclosure().value().same_representation(result.enclosure().value()))


def test_range_gap_after_failed_node_and_recovery() raises:
    for budget in [5, 6]:
        var rule = RangeAdaptive[_left_only, _unit](8)
        var result = _integrate(rule, 0, 1, 8, budget, None)
        assert_equal(result.evaluations(), budget)
        assert_true(not result.enclosure() and result.stop() == IntegralStop.evaluation_limit)
        var lo, hi = result.unresolved_panel().value()
        assert_true(lo == Rational(1, 2) and hi == 1)


def test_order_limit_is_not_a_goal_certificate() raises:
    var rule = RangeAdaptive[_sqrt, _sqrt_box](256)
    var result = _integrate(rule, Rational(1, 256), 1, 256, 64, None)
    _check(result, Rational(1365, 2048), 256, 64)
    assert_true(result.stop() == IntegralStop.evaluation_limit)
    assert_equal(rule.accepted, 0)
    # A short table need not prevent an exact real enclosure.
    var constant = RangeAdaptive[_one, _unit](256)
    var exact = _integrate(constant, 0, 1, 256, 5, None)
    assert_true(exact.stop() == IntegralStop.goal_met)
    assert_equal(exact.evaluations(), 2)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
