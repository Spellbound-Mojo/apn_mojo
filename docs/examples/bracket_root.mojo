"""Certify that the positive square root of two lies in a narrow bracket."""

from apn_mojo import Ball, BallContext, ball, calculus


def residual(x: Ball, /, *, context: BallContext) raises -> Ball:
    return ball.subtract(ball.square(x, context=context), 2, context=context)


def slope(x: Ball, /, *, context: BallContext) raises -> Ball:
    return ball.multiply(2, x, context=context)


def main() raises:
    var result = calculus.bracket_root[residual, slope](
        1, 2, width_bits=12, max_evaluations=32,
    )
    if result.bounds():
        var lo, hi = result.bounds().value()
        print("Root in", lo, "to", hi)
        print("Unique on [1, 2]", result.unique_on_input())
        print("Width goal met", result.stop() == calculus.RootStop.goal_met)
    var tight = calculus.bracket_root[residual, slope](
        1, 2, width_bits=128, max_evaluations=32, newton=True,
    )
    print("128-bit width goal met", tight.stop() == calculus.RootStop.goal_met)
