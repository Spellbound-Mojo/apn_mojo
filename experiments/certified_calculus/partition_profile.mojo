"""Pair fresh and seeded solves, excluding the preceding integral from both."""

from std.benchmark import keep
from std.sys import argv
from std.time import perf_counter_ns
from apn_mojo import Ball, BallContext, Rational, ball
from apn_mojo.calculus import integrate
from cases import _inverse_fourth, _inverse_square
from measure import Callback
from partitions import _check, _shifted, _zero, learn
from probe import _fifth, _fourth_of_fifth


def _shifted_pole(x: Ball, /, *, context: BallContext) raises -> Ball:
    return ball.add(1, _inverse_square(x, context=context), context=context)


def _one(x: Ball, /, *, context: BallContext) raises -> Ball:
    return Ball(1, precision=context.precision())


def _pair[f: Callback, d: Callback](
    name: String, lo: Rational, goal: Int, exact: Rational, cuts: List[Rational], trial: Int,
) raises:
    var inputs: List[List[Rational]] = [List[Rational](), cuts.copy()]
    var cold = integrate[f, d](lo, 1, abs_bits=goal, max_evaluations=65535)
    var start = perf_counter_ns()
    var seeded = integrate[f, d](lo, 1, abs_bits=goal, max_evaluations=65535, breakpoints=cuts)
    var pilot = max(1, perf_counter_ns() - start)
    _check(cold, exact)
    _check(seeded, exact)
    var repeats = max(1, min(10000, 20_000_000 // pilot))
    var times: List[Int] = [0, 0]
    for i in range(2):
        var method = (trial + i) % 2
        ref points = inputs[method]
        start = perf_counter_ns()
        for _ in range(repeats):
            var r = integrate[f, d](lo, 1, abs_bits=goal, max_evaluations=65535, breakpoints=points)
            keep(r.evaluations())
        times[method] = perf_counter_ns() - start
    print(name, goal, len(cuts) + 1, cold.evaluations(), seeded.evaluations(), repeats, times[0], times[1])


def main() raises:
    var trial = Int(argv()[1])
    for goal in [20, 32]:
        var seed, cuts = learn[_fifth, _fourth_of_fifth](0, 1, abs_bits=goal, max_evaluations=65535)
        _check(seed, Rational(1, 6))
        _pair[_shifted, _fourth_of_fifth]("fifth", 0, goal, Rational(7, 6), cuts, trial)
        if goal == 32:
            _pair[_one, _zero]("constant", 0, goal, 1, cuts, trial)
    var lo = Rational(1, 256)
    var seed, cuts = learn[_inverse_square, _inverse_fourth](lo, 1, abs_bits=12, max_evaluations=65535)
    _check(seed, 255)
    _pair[_shifted_pole, _inverse_fourth]("pole", lo, 12, Rational(255) + 1 - lo, cuts, trial)
