"""Scalar forms shared by root dispatch and elementwise mapping."""

from ..integer.value import Integer
from ..integer.math import comb as _integer_comb
from ..float.value import Float
from ..float._arithmetic import _FloatArgument
from ..float.context import ArithmeticContext
from ..float.special import zeta as _float_zeta
from ..ball.value import Ball
from ..ball.context import BallContext
from ..ball.special import zeta as _ball_zeta


def _float_riemann(x: _FloatArgument, /, *, context: Optional[ArithmeticContext]) raises -> Float:
    return _float_zeta(x, Integer(1), context=context)


def _ball_riemann(x: Ball, /, *, context: Optional[BallContext]) raises -> Ball:
    return _ball_zeta(x, Integer(1), context=context)


def _comb_repeated(N: Integer, k: Integer) raises -> Integer:
    return _integer_comb(N + k - 1, k)
