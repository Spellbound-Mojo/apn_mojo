"""Integrate a continuous function with a kink at one third."""

from apn_mojo import Ball, BallContext, Rational, ball, calculus


def distance(x: Ball, /, *, context: BallContext) raises -> Ball:
    return ball.abs(ball.subtract(x, Rational(1, 3), context=context), context=context)


def fourth(x: Ball, /, *, context: BallContext) raises -> Ball:
    # Both one-sided extensions are linear.
    return Ball(0, precision=context.precision())


def main() raises:
    var result = calculus.integrate[distance, fourth](
        0, 1, breakpoints=[Rational(1, 3)], abs_bits=60, max_evaluations=7,
    )
    print("Goal met", result.stop() == calculus.IntegralStop.goal_met)
    print("Calls", result.evaluations())
    if result.enclosure():
        print("Contains 5/18", ball.contains(result.enclosure().value(), Rational(5, 18)))
