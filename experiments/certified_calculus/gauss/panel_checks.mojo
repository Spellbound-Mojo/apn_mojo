"""Adversarial checks for mixed certified integration panels."""

from std.testing import TestSuite, assert_equal, assert_raises, assert_true
from apn_mojo import Ball, BallContext, ComplexBall, Integer, Rational, ball
from apn_mojo.calculus import IntegralResult, IntegralStop, integrate
from apn_mojo.calculus._evaluation import _Work
from apn_mojo.calculus.integration import _Samples, _initial_cover, _integrate, _refine, _split
from cases import _inverse_fourth, _inverse_limit, _inverse_square, _sqrt, _sqrt_box, _sqrt_fourth
from checks import _exception, _fail, _negative, _one, _one_box, _reject, _unknown, _zero
from limits import _late
from measure import Callback
from panels import _delayed, _inflated, _scaled
from probe import _exponential, _fifth, _fourth_of_fifth
from review import _at_16, _loose as _loose_range
from rule import Adaptive, Certificate, RangeAdaptive, Selection, _Progress, _cell_bits, _choose, _evaluate_order, _panel
from worker import _exp_limit, _fifth_limit
import _gauss_table as table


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


def test_precision_retry_restarts_probes_even_without_a_root_evaluation() raises:
    for cut_count in range(3):
        var cuts = List[Rational]()
        if cut_count == 2:
            cuts.append(Rational(1, 4))
        if cut_count:
            cuts.append(Rational(1, 2))
        var budget = 20 if cut_count == 1 else 64
        var rule = RangeAdaptive[_loose_range, _at_16](10, selection=.guarded, delay_grid=True)
        var result = _integrate(rule, 0, 1, 10, budget, BallContext(8, max_precision=16), cuts)
        _check(result, 1, 10, budget)
        assert_true(result.stop() == IntegralStop.goal_met)
        assert_equal(result.precision(), 16)
        assert_equal(rule.accepted, cut_count + 1)
        assert_true(rule.attempts > rule.accepted)
        if cut_count == 1:
            assert_equal(result.evaluations(), 20)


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


def _loose_unit(z: ComplexBall, /, *, context: BallContext) raises -> Optional[Rational]:
    return Rational(4294967296)


def test_grid_choice_and_invalid_widths() raises:
    assert_equal(_cell_bits(table.bits - 16), table.bits)
    assert_equal(_cell_bits(table.bits - 15), table.select_bits(table.bits + 1))
    assert_equal(_cell_bits(Int.max), table.max_bits)
    with assert_raises(contains="Unsupported quadrature cell width"):
        _ = table.pairs(table.first, table.bits - 1)


def test_high_order_can_promote_before_any_retry() raises:
    var width = _cell_bits(96)
    var work = _Work(96, 80, None)
    # A loose but valid certificate for one needs order 36. Only the
    # larger order set can use it. Width promotion costs no callbacks.
    var value = _panel[_one, _loose_unit](0, 1, 96, width, work)
    comptime if table.last < 36:
        assert_true(not value)
        assert_equal(work.calls, 1)
    else:
        assert_true(ball.contains(value.value(), Rational(1)))
        assert_equal(work.bits, 112)
        assert_equal(work.calls, 37)
        assert_equal(width, table.select_bits(144))
        var small = _panel[_one, _unit](0, 1, 96, width, work)
        assert_true(ball.contains(small.value(), Rational(1)))
        assert_equal(width, table.select_bits(144))


def test_working_precision_promotes_low_order_panels() raises:
    var width = _cell_bits(8)
    var work = _Work(8, 10, BallContext(128, max_precision=256))
    var initial = _panel[_one, _unit](0, 1, 8, width, work)
    assert_true(ball.contains(initial.value(), Rational(1)))
    assert_equal(width, table.bits)
    assert_true(work.increase())
    var retry = _panel[_one, _unit](0, 1, 8, width, work)
    assert_true(ball.contains(retry.value(), Rational(1)))
    assert_equal(width, table.max_bits)
    assert_equal(work.calls, 10)


def test_intermediate_grid_and_precision_retry() raises:
    comptime if table.bits == 128 and table.max_bits == 256 and table.last == 40:
        var middle = table.select_bits(129)
        assert_true(middle == 192 or middle == 256)
        assert_equal(_cell_bits(112), 128)
        assert_equal(_cell_bits(113), middle)
        assert_equal(_cell_bits(176), middle)
        assert_equal(_cell_bits(177), 256)
        # A large magnitude bound raises the grid before the first
        # node. A precision retry can raise it again, even at order 4.
        var rule = RangeAdaptive[_one, _loose_unit](96)
        var work = _Work(96, 42, BallContext(112, max_precision=224))
        var high = _choose[_loose_unit](0, 1, 96, work).value()
        var first = rule._evaluate(0, 1, high, work).value()
        assert_true(ball.contains(first, Rational(1)))
        assert_equal(rule.cell_bits, middle)
        assert_equal(rule.promotions, 1)
        assert_true(work.increase())
        var low = _choose[_unit](0, 1, 8, work).value()
        var second = rule._evaluate(0, 1, low, work).value()
        assert_true(ball.contains(second, Rational(1)))
        assert_equal(rule.cell_bits, 256)
        var expected: Int = 2 if middle == 192 else 1
        assert_equal(rule.promotions, expected)
        assert_equal(work.calls, 42)


def test_monitor_allows_scaled_integrals_to_retry_at_higher_precision() raises:
    comptime if table.last == 40 and table.max_bits >= 192:
        comptime Rule = RangeAdaptive[_scaled, _inflated[32]]
        for goal in [128, 200]:
            if goal == 200 and table.max_bits < 256:
                continue
            var rule = Rule(goal, keep_wider=True, patience=2, selection=.first)
            var work = _Work(goal, 4095, None)
            var best = Ball.indeterminate()
            var result = _refine[Rule, True](rule, 0, 1, goal, work, best).value()
            assert_true(result.stop() == IntegralStop.goal_met)
            assert_true(best.accuracy_bits() >= goal and work.bits > goal + 16)
            assert_equal(rule.cell_bits, table.max_bits)


def test_retention_reserves_the_baseline_and_every_node() raises:
    var goal = 4 * table.last
    for budget in range(table.last, table.last + 7):
        var plain = RangeAdaptive[_fifth, _fifth_limit](goal, keep_wider=True)
        var smooth = Adaptive[_fifth, _fourth_of_fifth, _fifth_limit](goal, keep_wider=True)
        var a = _integrate(plain, 0, 1, goal, budget, None)
        var b = _integrate(smooth, 0, 1, goal, budget, None)
        _check(a, Rational(1, 6), goal, budget)
        _check(b, Rational(1, 6), goal, budget)
        assert_true(a.stop() == IntegralStop.evaluation_limit and b.stop() == IntegralStop.evaluation_limit)
        assert_equal(plain.retained, Int(budget >= table.last + 2))
        assert_equal(smooth.retained, Int(budget >= table.last + 5))
        if plain.retained:
            assert_true(a.enclosure().value().accuracy_bits() >= goal - 16)
        if smooth.retained:
            assert_true(b.enclosure().value().accuracy_bits() >= goal - 16)


def _failed_pair(x: Ball, /, *, context: BallContext) raises -> Ball:
    if x.lower_rational() > Rational(9, 10):
        return Ball.indeterminate()
    if x.radius() > Rational(1, 4):
        return Ball.from_interval(0, 2, precision=context.precision().value())
    return _one(x, context=context)


def test_failed_extra_node_cannot_erase_a_finite_baseline() raises:
    var goal = 4 * table.last
    var rule = RangeAdaptive[_failed_pair, _unit](goal, keep_wider=True)
    var work = _Work(goal, table.last + 2, None)
    var samples = _Samples()
    var root = _initial_cover(Rational(0), Rational(1), rule, samples, work)
    assert_equal(rule.retained, 0)
    assert_true(work.calls > 3 and work.calls <= work.max_calls)
    assert_true(root[0].area.is_finite())
    assert_equal(root[0].area.lower_rational(), Rational(0))
    assert_equal(root[0].area.upper_rational(), Rational(2))


def _imprecise_nodes(x: Ball, /, *, context: BallContext) raises -> Ball:
    if x.radius() > Rational(1, 4):
        return Ball.from_interval(0, 2, precision=context.precision().value())
    return Ball.from_interval(-10, 10, precision=context.precision().value())


def test_actual_radius_decides_even_after_the_screen_passes() raises:
    var goal = 4 * table.last
    var rule = RangeAdaptive[_imprecise_nodes, _unit](goal, keep_wider=True)
    var result = _integrate(rule, 0, 1, goal, table.last + 2, None)
    _check(result, 1, goal, table.last + 2)
    assert_equal(rule.retained, 0)
    assert_equal(result.enclosure().value().upper_rational(), Rational(2))
    var exact = RangeAdaptive[_one, _unit](goal, keep_wider=True)
    var one = _integrate(exact, 0, 1, goal, table.last + 2, None)
    assert_equal(one.evaluations(), 2)
    assert_true(one.stop() == IntegralStop.goal_met)


def test_retention_can_close_a_gap_without_claiming_the_goal() raises:
    var goal = 4 * table.last
    var rule = RangeAdaptive[_nodes_only, _unit](goal, keep_wider=True)
    var result = _integrate(rule, 0, 1, goal, table.last + 2, None)
    _check(result, 1, goal, table.last + 2)
    assert_equal(rule.retained, 1)
    assert_true(result.stop() == IntegralStop.evaluation_limit)


def _nodes_only(x: Ball, /, *, context: BallContext) raises -> Ball:
    if x.radius() > Rational(1, 4):
        return Ball.indeterminate()
    return _one(x, context=context)


def test_progress_requires_new_retention_and_small_radius_changes() raises:
    var progress = _Progress(0)
    var wide = Ball(0, 15)
    var narrow = Ball(0, 13)
    assert_true(not progress.stalled(wide, 1, 1, 2))
    assert_true(not progress.stalled(wide, 2, 3, 2))
    assert_true(not progress.stalled(wide, 3, 4, 2))  # Incomplete sweep.
    assert_true(not progress.stalled(narrow, 4, 5, 2))  # Same bits, > 1/8 gain.
    assert_true(not progress.stalled(narrow, 8, 7, 2))
    assert_true(not progress.stalled(narrow, 16, 7, 2))  # Only real fallback.
    assert_true(not progress.stalled(narrow, 32, 9, 2))
    assert_true(progress.stalled(narrow, 64, 11, 2))


def test_plateau_returns_a_complete_bound_and_charges_the_preview() raises:
    comptime Rule = RangeAdaptive[_fifth, _fifth_limit]
    var goal = 4 * table.last + 32
    var rule = Rule(goal, keep_wider=True, patience=2)
    var work = _Work(goal, 65535, None)
    var best = Ball.indeterminate()
    var result = _refine[Rule, True](rule, 0, 1, goal, work, best)
    assert_true(not result and work.available() and rule.retained > 1)
    assert_true(ball.contains(best, Rational(1, 6)) and best.accuracy_bits() < goal)
    assert_equal(rule.previews, 1)
    var blind = Rule(goal, keep_wider=True, patience=2, lookahead=False)
    var other = _Work(goal, 65535, None)
    var bound = Ball.indeterminate()
    assert_true(not _refine[Rule, True](blind, 0, 1, goal, other, bound))
    assert_equal(work.calls, other.calls + 1)
    assert_true(best.same_representation(bound))


def test_monitor_respects_goal_budget_and_gap() raises:
    comptime Rule = RangeAdaptive[_fifth, _fifth_limit]
    for goal in [40, 4 * table.last + 32]:
        var rule = Rule(goal, keep_wider=True, patience=2)
        var work = _Work(goal, 64, None)
        var best = Ball.indeterminate()
        var result = _refine[Rule, True](rule, 0, 1, goal, work, best).value()
        _check(result, Rational(1, 6), goal, 64)
        assert_equal(result.stop() == IntegralStop.goal_met, goal == 40)
        assert_equal(rule.previews, 0)
    comptime Missing = RangeAdaptive[_unknown, _unit]
    var missing = Missing(40, keep_wider=True, patience=2)
    var calls = _Work(40, 64, None)
    var area = Ball.indeterminate()
    var gap = _refine[Missing, True](missing, 0, 1, 40, calls, area).value()
    assert_true(not gap.enclosure() and gap.stop() == IntegralStop.evaluation_limit)
    assert_equal(gap.evaluations(), 64)


def test_monitor_preserves_precision_retries() raises:
    comptime Rule = Adaptive[_third, _zero, _unit]
    var rule = Rule(20, keep_wider=True, patience=2)
    var work = _Work(20, 512, BallContext(8, max_precision=64))
    var best = Ball.indeterminate()
    var result = _refine[Rule, True](rule, 0, 1, 20, work, best).value()
    _check(result, Rational(1, 3), 20, 512)
    assert_true(result.stop() == IntegralStop.goal_met and result.precision() > 8)


def test_preview_protects_a_late_certificate() raises:
    comptime if table.last == 40 and table.max_bits == 192:
        comptime Rule = RangeAdaptive[_exponential, _late[6]]
        var rule = Rule(128, keep_wider=True, patience=2)
        # With this budget one extra certificate would cost the goal.
        var work = _Work(128, 5014, None)
        var best = Ball.indeterminate()
        var result = _refine[Rule, True](rule, 0, 1, 128, work, best).value()
        assert_true(result.stop() == IntegralStop.goal_met and rule.previews > 0)
        assert_equal(result.evaluations(), 5014)


def _expanded_box(z: ComplexBall, /, *, context: BallContext) raises -> Optional[Rational]:
    assert_equal(z.real().lower_rational(), Rational(-49, 32))
    assert_equal(z.real().upper_rational(), Rational(81, 32))
    assert_equal(z.imag().lower_rational(), Rational(-63, 32))
    assert_equal(z.imag().upper_rational(), Rational(63, 32))
    return Rational(1)


def test_ellipse_uses_the_right_box_and_exponent() raises:
    var goal = 4 * table.last
    var work = _Work(goal, 128, None)
    var small = _choose[_one_box](0, 1, goal, work).value()
    var large = _choose[_expanded_box, 3](0, 1, goal, work).value()
    assert_true(not small.fits and large.fits and large.n < small.n)
    assert_equal(small.error, Rational(25, Integer(1) << (4 * small.n)))
    assert_equal(large.error, Rational(25, Integer(1) << (6 * large.n)))
    assert_equal(work.calls, 2)


def _refused_expansion[f: Callback, certify: Certificate](exact: Rational) raises:
    # On [4, 9] the first rectangle stays positive. The second contains zero.
    var goal = 4 * table.last
    var baseline = RangeAdaptive[f, certify](goal, keep_wider=True)
    var enlarged = RangeAdaptive[f, certify](goal, keep_wider=True, selection=.first)
    var a = _Work(goal, 128, None)
    var b = _Work(goal, 128, None)
    var samples = _Samples()
    var x = _initial_cover(4, 9, baseline, samples, a)
    var y = _initial_cover(4, 9, enlarged, samples, b)
    assert_true(ball.contains(y[0].area, exact))
    assert_true(x[0].area.same_representation(y[0].area))
    assert_equal(enlarged.retained, 1)
    assert_equal(enlarged.expansions, 1)
    assert_equal(enlarged.upgrades, 0)
    assert_equal(b.calls, a.calls + 1)


def test_larger_box_crossing_a_pole_or_cut_preserves_the_first_proof() raises:
    _refused_expansion[_inverse_square, _inverse_limit](Rational(5, 36))
    _refused_expansion[_sqrt, _sqrt_box](Rational(38, 3))


def _poor_expansion[mode: Int](z: ComplexBall, /, *, context: BallContext) raises -> Optional[Rational]:
    if z.imag().upper_rational() <= 1:
        return Rational(1)
    comptime if mode == 1:
        return Rational(-1)
    elif mode == 2:
        raise Error("expanded proof failed")
    else:
        return Rational(Integer(1) << 128)


def test_worse_proof_does_not_replace_the_original_and_errors_propagate() raises:
    var goal = 4 * table.last
    var work = _Work(goal, 128, None)
    var weak = RangeAdaptive[_one, _poor_expansion[0]](goal, selection=.first)
    var order = weak._order(0, 1, 0, work).value()
    assert_equal(order.log_rho, 2)
    assert_equal(work.calls, 2)
    var bad = RangeAdaptive[_one, _poor_expansion[1]](goal, selection=.first)
    with assert_raises(contains="nonnegative"):
        _ = bad._order(0, 1, 0, work)
    var throwing = RangeAdaptive[_one, _poor_expansion[2]](goal, selection=.first)
    with assert_raises(contains="expanded proof failed"):
        _ = throwing._order(0, 1, 0, work)
    assert_equal(work.calls, 6)


def test_expansion_protects_the_original_node_and_fallback_budget() raises:
    var goal = 4 * table.last
    for budget in range(table.last + 1, table.last + 7):
        var plain = RangeAdaptive[_fifth, _fifth_limit](goal, keep_wider=True, selection=.first)
        var smooth = Adaptive[_fifth, _fourth_of_fifth, _fifth_limit](goal, keep_wider=True, selection=.first)
        var a = _integrate(plain, 0, 1, goal, budget, None)
        var b = _integrate(smooth, 0, 1, goal, budget, None)
        _check(a, Rational(1, 6), goal, budget)
        _check(b, Rational(1, 6), goal, budget)
        assert_equal(plain.expansions, Int(budget >= table.last + 3))
        assert_equal(smooth.expansions, Int(budget >= table.last + 6))
        assert_equal(plain.retained, Int(budget == table.last + 2))
        assert_equal(smooth.retained, Int(budget == table.last + 5))


def test_expansion_meets_the_exp_goal_and_honors_a_rounding_floor() raises:
    comptime if table.last == 40 and table.max_bits >= 192:
        comptime Rule = RangeAdaptive[_exponential, _exp_limit]
        var rule = Rule(155, keep_wider=True, patience=2, selection=.first)
        var solved = _integrate(rule, 0, 1, 155, 1023, None)
        assert_true(solved.stop() == IntegralStop.goal_met)
        assert_true(solved.enclosure().value().accuracy_bits() >= 155)
        assert_equal(solved.evaluations(), 30)
        assert_equal(rule.attempts, 2)
        assert_equal(rule.upgrades, 1)
        var limited = Rule(192, keep_wider=True, patience=2, selection=.first)
        var work = _Work(192, 65535, None)
        var best = Ball.indeterminate()
        var result = _refine[Rule, True](limited, 0, 1, 192, work, best)
        comptime if table.max_bits == 192:
            assert_true(not result and work.available() and limited.upgrades > 1)
            assert_true(best.accuracy_bits() >= 180 and best.accuracy_bits() < 192)
        elif table.max_bits == 256:
            assert_true(result.value().stop() == IntegralStop.goal_met)
            assert_true(best.accuracy_bits() >= 192 and limited.upgrades == 1)
            assert_equal(work.calls, 38)


def test_tighter_coefficient_is_applied_to_both_certificates() raises:
    var work = _Work(48, 128, None)
    var small = _choose[_one_box](0, 1, 48, work, selection=.tight_first).value()
    var large = _choose[_expanded_box, 3](0, 1, 48, work, selection=.tight_first).value()
    assert_equal(small.error, Rational(5, Integer(1) << (4 * small.n + 1)))
    assert_equal(large.error, Rational(5, Integer(1) << (6 * large.n + 1)))
    assert_equal(work.calls, 2)


def test_compare_preserves_the_first_fit_on_refusal_or_higher_cost() raises:
    var costly = RangeAdaptive[_one, _poor_expansion[0]](80, selection=.cost)
    var work = _Work(80, 128, None)
    var order = costly._order(0, 1, 0, work).value()
    assert_true(order.fits and order.n == 24 and order.log_rho == 2)
    assert_equal(work.calls, 2)
    var pole = RangeAdaptive[_inverse_square, _inverse_limit](80, selection=.cost)
    var area = _integrate(pole, 4, 9, 80, 128, None)
    _check(area, Rational(5, 36), 80, 128)
    assert_true(area.stop() == IntegralStop.goal_met)
    assert_true(pole.expansions == 1 and pole.upgrades == 0 and pole.accepted == 1)


def test_compare_skips_children_and_unprofitable_orders() raises:
    var work = _Work(80, 128, None)
    var child = RangeAdaptive[_one, _unit](80, selection=.cost)
    var order = child._order(0, 1, 1, work).value()
    assert_true(order.fits and order.log_rho == 2 and child.expansions == 0)
    var small = RangeAdaptive[_one, _unit](40, selection=.tight_cost)
    var cheapest = small._order(0, 1, 0, work).value()
    assert_true(cheapest.n == 12 and small.expansions == 0)
    assert_equal(work.calls, 2)


def test_compare_reserves_first_fit_and_fallback_before_spending() raises:
    for budget in range(25, 32):
        var plain = RangeAdaptive[_exponential, _exp_limit](80, selection=.cost)
        var smooth = Adaptive[_exponential, _exponential, _exp_limit](80, selection=.cost)
        var a = _integrate(plain, 0, 1, 80, budget, None)
        var b = _integrate(smooth, 0, 1, 80, budget, None)
        assert_true(a.stop() == IntegralStop.goal_met and b.stop() == IntegralStop.goal_met)
        assert_equal(a.evaluations(), 18 if budget >= 27 else 25)
        assert_equal(b.evaluations(), 18 if budget >= 30 else 25)
        assert_equal(plain.upgrades, Int(budget >= 27))
        assert_equal(smooth.upgrades, Int(budget >= 30))


def test_tighter_bound_needs_cost_comparison_at_155_bits() raises:
    comptime if table.last == 40 and table.max_bits >= 192:
        for choice in [Selection.first, Selection.cost, Selection.tight_first, Selection.tight_cost, Selection.guarded]:
            var rule = RangeAdaptive[_exponential, _exp_limit](155, selection=choice)
            var result = _integrate(rule, 0, 1, 155, 128, None)
            assert_true(result.stop() == IntegralStop.goal_met)
            assert_equal(result.evaluations(), 41 if choice == Selection.tight_first else 30)
            assert_equal(rule.upgrades, Int(choice != Selection.tight_first))
            assert_equal(rule.accepted, 1)


def _tent(x: Ball, /, *, context: BallContext) raises -> Ball:
    var d = ball.abs(ball.subtract(x, Rational(1, 2), context=context), context=context)
    return ball.maximum(0, ball.fma(-200, d, 1, context=context), context=context)


def _centered(x: Ball, /, *, context: BallContext) raises -> Ball:
    return ball.fma(2, x, -1, context=context)


def _centered_limit(z: ComplexBall, /, *, context: BallContext) raises -> Optional[Rational]:
    var x = _centered(z.real(), context=context)
    return x.magnitude_upper().to_rational_exact() + 2 * z.imag().magnitude_upper().to_rational_exact()


def test_cancellation_and_hidden_peak_use_the_complete_enclosure() raises:
    for choice in [Selection.first, Selection.cost, Selection.tight_first, Selection.tight_cost, Selection.guarded]:
        var odd = RangeAdaptive[_centered, _centered_limit](80, selection=choice)
        var zero = _integrate(odd, 0, 1, 80, 64, None)
        _check(zero, Rational(0), 80, 64)
        assert_true(zero.stop() == IntegralStop.goal_met)
        # All 24 samples of the whole/half eight-node estimator miss this
        # peak. A refused analytic proof must leave real coverage intact.
        var peak = RangeAdaptive[_tent, _reject](16, selection=choice)
        var early = _integrate(peak, 0, 1, 16, 24, None)
        _check(early, Rational(1, 200), 16, 24)
        assert_true(early.stop() == IntegralStop.evaluation_limit and peak.accepted == 0)


def test_guarded_orders_keep_scheduling_margin_separate_from_remainder() raises:
    var work = _Work(44, 64, None)
    var cost = _choose[_unit](0, 1, 44, work, selection=.cost).value()
    var guarded = _choose[_unit](0, 1, 44, work, selection=.guarded).value()
    var tight = _choose[_unit](0, 1, 44, work, selection=.tight_cost).value()
    assert_equal(cost.n, 16)
    assert_equal(tight.n, 12)
    assert_equal(guarded.n, cost.n)
    assert_equal(guarded.error, cost.error)
    assert_equal(10 * guarded.remainder(), cost.remainder())
    assert_equal(tight.remainder(), tight.error)


def test_guarded_selection_preserves_short_cover_and_precision_retry() raises:
    comptime if table.last == 40 and table.max_bits == 192:
        var pole = RangeAdaptive[_inverse_square, _inverse_limit](
            136, keep_wider=True, patience=2, selection=.guarded,
        )
        var area = _integrate(pole, Rational(1, 256), 1, 136, 41, None)
        _check(area, Rational(255), 136, 41)
        comptime Scaled = RangeAdaptive[_scaled, _inflated[32]]
        var scaled = Scaled(123, keep_wider=True, patience=2, selection=.guarded)
        var work = _Work(123, 96, None)
        var best = Ball.indeterminate()
        var result = _refine[Scaled, True](scaled, 0, 1, 123, work, best).value()
        assert_true(result.stop() == IntegralStop.goal_met and result.precision() > 139)
        assert_true(result.evaluations() <= 96)


def test_delayed_grid_preserves_arithmetic_and_charges_nodes_once() raises:
    comptime if table.last == 40 and table.bits == 128 and table.max_bits == 256:
        if table.select_bits(129) != 192:
            return
        for goal in [112, 113, 115, 116, 176, 177, 178, 179]:
            var rule = RangeAdaptive[_exponential, _exp_limit](
                goal, selection=.guarded, delay_grid=True,
            )
            var result = _integrate(rule, 0, 1, goal, 64, None)
            assert_true(result.stop() == IntegralStop.goal_met)
            assert_equal(result.precision(), goal + 16)
            assert_equal(result.evaluations(), 26 if goal <= 116 else 34)
            assert_equal(rule.attempts, 2)
            assert_equal(rule.accepted, 1)
            var width: Int = 128 if goal <= 115 else (192 if goal <= 178 else 256)
            assert_equal(rule.cell_bits, width)
            assert_equal(rule.promotions, Int(goal == 116 or goal == 179))


def test_delayed_grid_respects_scale_and_retries() raises:
    comptime if table.last == 40 and table.bits == 128 and table.max_bits >= 192:
        var rule = RangeAdaptive[_scaled, _inflated[32]](96, selection=.guarded, delay_grid=True)
        var work = _Work(96, 256, None)
        var order = rule._order(0, 1, 0, work).value()
        assert_true(order.fits and not order.can_delay(96, 128))
        _ = rule._evaluate(0, 1, order, work, root=True)
        assert_equal(rule.cell_bits, table.select_bits(144))
        assert_equal(rule.promotions, 1)
        var retry = RangeAdaptive[_exponential, _exp_limit](112, selection=.guarded, delay_grid=True)
        var calls = _Work(112, 128, BallContext(128, max_precision=256))
        var low = retry._order(0, 1, 0, calls).value()
        _ = retry._evaluate(0, 1, low, calls, root=True)
        assert_equal(retry.cell_bits, 128)
        assert_true(calls.increase())
        var high = retry._order(0, 1, 0, calls).value()
        _ = retry._evaluate(0, 1, high, calls, root=True)
        assert_equal(retry.cell_bits, table.select_bits(256))
        assert_equal(retry.promotions, 1)
        assert_equal(calls.calls, 52)


def test_mapped_nodes_preserve_complete_proofs() raises:
    comptime if table.last == 40 and table.max_bits >= 192:
        for goal in [56, 80, 112, 155, 177]:
            var direct = RangeAdaptive[_exponential, _exp_limit](
                goal, selection=.guarded, delay_grid=True,
            )
            var mapped = RangeAdaptive[_exponential, _exp_limit, True](
                goal, selection=.guarded, delay_grid=True,
            )
            var a = _integrate(direct, 0, 1, goal, 96, None)
            var b = _integrate(mapped, 0, 1, goal, 96, None)
            assert_true(a.stop() == IntegralStop.goal_met and b.stop() == a.stop())
            assert_equal(a.evaluations(), b.evaluations())
            assert_equal(a.precision(), b.precision())
            assert_true(a.enclosure().value().same_representation(b.enclosure().value()))


def test_mapped_budget_reserves_replay_and_charges_nonfinite_nodes() raises:
    comptime if table.last >= 24:
        for extra in [0, 1]:
            var work = _Work(80, 25 + extra, None)
            var order = _choose[_unit](0, 1, 80, work).value()
            assert_equal(order.n, 24)
            var width = table.bits
            var area = _evaluate_order[_unknown, True](0, 1, order, width, work)
            assert_true(not area)
            # A tight budget forces streaming, which stops at the first failure.
            assert_equal(work.calls, 2 if extra == 0 else 25)
            assert_true(work.available())
        var work = _Work(80, 26, None)
        var order = _choose[_unit](0, 1, 80, work).value()
        var width = table.bits
        with assert_raises(contains="unexpected real callback"):
            _ = _evaluate_order[_fail, True](0, 1, order, width, work)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
