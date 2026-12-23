"""Positive real integrands with a nearby pole or principal branch cut."""

from apn_mojo import Ball, BallContext, ComplexBall, Rational, ball


def _sqrt(x: Ball, /, *, context: BallContext) raises -> Ball:
    return ball.sqrt(x, context=context)


def _sqrt_box(z: ComplexBall, /, *, context: BallContext) raises -> Optional[Rational]:
    # Keep the entire rectangle strictly to the right of the branch cut.
    if not z.real().certainly_positive():
        return None
    var m = z.real().magnitude_upper().to_rational_exact() + z.imag().magnitude_upper().to_rational_exact()
    return m + 1


def _sqrt_fourth(x: Ball, /, *, context: BallContext) raises -> Ball:
    var p = ball.multiply(ball.pow_int(x, 3, context=context), _sqrt(x, context=context), context=context)
    return ball.divide(Rational(-15, 16), p, context=context)


def _inverse_square(x: Ball, /, *, context: BallContext) raises -> Ball:
    return ball.divide(1, ball.square(x, context=context), context=context)


def _inverse_fourth(x: Ball, /, *, context: BallContext) raises -> Ball:
    return ball.divide(120, ball.pow_int(x, 6, context=context), context=context)


def _inverse_limit(z: ComplexBall, /, *, context: BallContext) raises -> Optional[Rational]:
    if not z.real().certainly_positive():
        return None
    return Rational(1) / (z.real().lower_rational() ** 2)
