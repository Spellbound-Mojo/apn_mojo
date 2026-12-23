"""Bound the integral of exp(x) from zero to one."""

from apn_mojo import Ball, BallContext, ball, calculus


def exponential(x: Ball, /, *, context: BallContext) raises -> Ball:
    return ball.exp(x, context=context)


def main() raises:
    # Every derivative of exp is exp, including the fourth.
    var result = calculus.integrate[exponential, exponential](
        0, 1, abs_bits=40, max_evaluations=512,
    )
    if result.enclosure():
        var bound = result.enclosure().value()
        print("Midpoint", bound.midpoint())
        print("Error radius", bound.radius())
        print("Goal met", result.stop() == calculus.IntegralStop.goal_met)
    else:
        print("Unresolved panel", result.unresolved_panel().value())
