"""Certify the integral of exp on [0, 1] with an analytic bound."""

from apn_mojo import Ball, BallContext, ComplexBall, Rational, ball, calculus


def exponential(x: Ball, /, *, context: BallContext) raises -> Ball:
    return ball.exp(x, context=context)


def exp_bound(z: ComplexBall, /, *, context: BallContext) raises -> Optional[Rational]:
    # exp is entire and |exp(x + iy)| = exp(x). Bound the right edge.
    var right = Ball(z.real().upper_rational(), precision=context.precision())
    var value = ball.exp(right, context=context)
    if not value.is_finite():
        return None
    return value.upper_rational()


def main() raises:
    var r = calculus.integrate[exponential, analytic_bound=exp_bound](
        0, 1, abs_bits=112, max_evaluations=40,
    )
    print("Goal met", r.stop() == calculus.IntegralStop.goal_met)
    if r.enclosure():
        var reference = ball.subtract(ball.euler_e_ball(192), 1, context=BallContext(192))
        print("Contains e - 1", ball.contains_ball(r.enclosure().value(), reference))
