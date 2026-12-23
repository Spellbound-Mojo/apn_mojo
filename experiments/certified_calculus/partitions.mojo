"""Reuse only exact geometry from a successful adaptive solve."""

from std.testing import TestSuite, assert_equal, assert_true
from apn_mojo import Ball, BallContext, Rational, ball
from apn_mojo.calculus import IntegralResult, IntegralStop, integrate
from apn_mojo.calculus._evaluation import _Work
from apn_mojo.calculus.integration import _Panel, _PanelRule, _RealRule, _Samples, _integrate
from measure import Callback
from probe import _fifth, _fourth_of_fifth


@fieldwise_init
struct _Recorder[f: Callback, fourth: Callback](_PanelRule):
    comptime Rule = _RealRule[Self.f, Self.fourth, True]
    comptime uses_points = Self.Rule.uses_points
    var cuts: List[Rational]

    def area(
        mut self, lo: Rational, hi: Rational, depth: Int, indices: Tuple[Int, Int, Int],
        mut samples: _Samples, mut work: _Work,
    ) raises -> Ball:
        var rule = Self.Rule()
        return rule.area(lo, hi, depth, indices, samples, work)

    def on_goal(mut self, nodes: List[_Panel]):
        # Left-to-right traversal avoids sorting or reconstructing cuts from
        # rounded samples. Emit the left end of every leaf after the first.
        var pending: List[Int] = [0]
        var first = True
        while len(pending) > 0:
            var i = pending.pop()
            var left = nodes[i].left
            if left:
                pending.append(left + 1)
                pending.append(left)
            elif first:
                first = False
            else:
                self.cuts.append(nodes[i].lo)


def learn[f: Callback, fourth: Callback](
    a: Rational, b: Rational, *, abs_bits: Int, max_evaluations: Int,
    context: Optional[BallContext] = None, breakpoints: List[Rational] = List[Rational](),
) raises -> Tuple[IntegralResult, List[Rational]]:
    """Capture the final Simpson partition. Failed or trivial solves return no cuts."""
    var recorder = _Recorder[f, fourth](List[Rational]())
    var result = _integrate(recorder, a, b, abs_bits, max_evaluations, context, breakpoints)
    var cuts = List[Rational]()
    swap(cuts, recorder.cuts)
    return (result^, cuts^)


def _shifted(x: Ball, /, *, context: BallContext) raises -> Ball:
    return ball.add(1, _fifth(x, context=context), context=context)


def _third(x: Ball, /, *, context: BallContext) raises -> Ball:
    return Ball(Rational(1, 3), precision=context.precision())


def _zero(x: Ball, /, *, context: BallContext) raises -> Ball:
    return Ball(0, precision=context.precision())


def _check(r: IntegralResult, exact: Rational) raises:
    assert_true(r.stop() == IntegralStop.goal_met)
    assert_true(ball.contains(r.enclosure().value(), exact))


def test_fresh_function_values_and_shared_endpoints() raises:
    var source, cuts = learn[_fifth, _fourth_of_fifth](0, 1, abs_bits=20, max_evaluations=128)
    _check(source, Rational(1, 6))
    var pieces = len(cuts) + 1
    assert_true(pieces > 1)
    assert_equal(source.evaluations(), 4 * pieces)
    var budget = 3 * pieces + 1
    var replay = integrate[_shifted, _fourth_of_fifth](
        0, 1, abs_bits=20, max_evaluations=budget, breakpoints=cuts,
    )
    _check(replay, Rational(7, 6))
    assert_equal(replay.evaluations(), budget)
    var cold = integrate[_shifted, _fourth_of_fifth](0, 1, abs_bits=20, max_evaluations=budget)
    assert_true(cold.stop() == IntegralStop.evaluation_limit)


def test_relearn_at_higher_precision_preserves_exact_initial_cuts() raises:
    var cut = Rational(1, 3)
    var a, initial = learn[_fifth, _fourth_of_fifth](
        0, 1, abs_bits=16, max_evaluations=256, breakpoints=[cut],
    )
    var b, refined = learn[_shifted, _fourth_of_fifth](
        0, 1, abs_bits=28, max_evaluations=512, breakpoints=initial,
    )
    _check(a, Rational(1, 6))
    _check(b, Rational(7, 6))
    assert_true(b.precision() > a.precision() and len(refined) > len(initial))
    var found = False
    var prev = Rational(0)
    for x in refined:
        assert_true(prev < x and x < 1)
        found = found or x == cut
        prev = x
    assert_true(found)


def test_discard_intermediate_precision_trees() raises:
    var r, cuts = learn[_third, _zero](
        0, 1, abs_bits=48, max_evaluations=64, context=BallContext(8, max_precision=64),
    )
    _check(r, Rational(1, 3))
    assert_equal(r.precision(), 64)
    assert_equal(len(cuts), 0)


def test_no_stale_certificate_or_partial_geometry() raises:
    var a, cuts = learn[_fifth, _fourth_of_fifth](0, 1, abs_bits=20, max_evaluations=128)
    _check(a, Rational(1, 6))
    var b, partial = learn[_shifted, _fourth_of_fifth](
        0, 1, abs_bits=20, max_evaluations=1, breakpoints=cuts,
    )
    assert_true(not b.enclosure() and b.unresolved_panel().value()[0] == cuts[0])
    assert_equal(b.evaluations(), 1)
    assert_equal(len(partial), 0)
    var c, limited = learn[_fifth, _fourth_of_fifth](0, 1, abs_bits=20, max_evaluations=8)
    assert_true(c.stop() == IntegralStop.evaluation_limit and c.enclosure())
    assert_equal(len(limited), 0)
    var d, empty = learn[_third, _zero](1, 1, abs_bits=20, max_evaluations=1)
    _check(d, 0)
    assert_equal(len(empty), 0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
