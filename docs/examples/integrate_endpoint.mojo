"""Integrate (1 + x) / sqrt(x) on [0, 1] via x = t²."""

from apn_mojo import Ball, BallContext, Rational, ball, calculus


def transformed(t: Ball, /, *, context: BallContext) raises -> Ball:
    # The Jacobian cancels sqrt(x) before we evaluate at t = 0.
    return ball.fma(2, ball.square(t, context=context), 2, context=context)


def fourth(t: Ball, /, *, context: BallContext) raises -> Ball:
    return Ball(0, precision=context.precision())


def main() raises:
    var r = calculus.integrate[transformed, fourth](0, 1, abs_bits=64, max_evaluations=4)
    print("Goal met", r.stop() == calculus.IntegralStop.goal_met)
    if r.enclosure():
        print("Contains 8/3", ball.contains(r.enclosure().value(), Rational(8, 3)))
