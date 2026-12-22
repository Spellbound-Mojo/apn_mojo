"""Probability and information functions for ball operands."""

from .context import BallContext
from .value import Ball, _BallArgument
from ._information import (
    _ball_information,
    _SOFTPLUS, _EXPIT, _LOG_EXPIT, _LOGIT, _ENTR, _LOGADDEXP, _XLOGY, _XLOG1PY, _REL_ENTR, _KL_DIV,
)


def softplus(value: _BallArgument, *, context: Optional[BallContext] = None) raises -> Ball:
    """Compute `log(1 + exp(x))` without forming a large exponential.

    An unbounded input gives an unbounded result.

    Args:
        value: The real input.
        context: The result precision, by default the largest operand precision.

    Returns:
        A ball enclosing all results, or an indeterminate ball outside the domain.

    Raises:
        If the enclosure calculation exceeds the supported range.
    """
    return _ball_information(_SOFTPLUS, value, value, context)


def expit(value: _BallArgument, *, context: Optional[BallContext] = None) raises -> Ball:
    """Compute the logistic sigmoid `1 / (1 + exp(-x))`.

    An unbounded input gives the interval from zero to one.

    Args:
        value: The log odds.
        context: The result precision, by default the largest operand precision.

    Returns:
        A ball enclosing all results, or an indeterminate ball outside the domain.

    Raises:
        If the enclosure calculation exceeds the supported range.
    """
    return _ball_information(_EXPIT, value, value, context)


def log_expit(value: _BallArgument, *, context: Optional[BallContext] = None) raises -> Ball:
    """Compute the natural logarithm of the logistic sigmoid.

    The calculation preserves the small negative tail for large positive inputs.

    Args:
        value: The log odds.
        context: The result precision, by default the largest operand precision.

    Returns:
        A ball enclosing all results, or an indeterminate ball outside the domain.

    Raises:
        If the enclosure calculation exceeds the supported range.
    """
    return _ball_information(_LOG_EXPIT, value, value, context)


def logit(value: _BallArgument, *, context: Optional[BallContext] = None) raises -> Ball:
    """Compute the log odds `log(x / (1 - x))`.

    An input touching or crossing zero or one is indeterminate.

    Args:
        value: The probability.
        context: The result precision, by default the largest operand precision.

    Returns:
        A ball enclosing all results, or an indeterminate ball outside the domain.

    Raises:
        If the enclosure calculation exceeds the supported range.
    """
    return _ball_information(_LOGIT, value, value, context)


def entr(value: _BallArgument, *, context: Optional[BallContext] = None) raises -> Ball:
    """Compute the entropy contribution `-x * log(x)`.

    Zero contributes zero. A negative input makes the result indeterminate.

    Args:
        value: The nonnegative weight.
        context: The result precision, by default the largest operand precision.

    Returns:
        A ball enclosing all results, or an indeterminate ball outside the domain.

    Raises:
        If the enclosure calculation exceeds the supported range.
    """
    return _ball_information(_ENTR, value, value, context)


def logaddexp(x: _BallArgument, y: _BallArgument, *, context: Optional[BallContext] = None) raises -> Ball:
    """Compute `log(exp(x) + exp(y))` in log space.

    The calculation shifts by the larger operand before exponentiation.

    Args:
        x: The first log weight.
        y: The second log weight.
        context: The result precision, by default the largest operand precision.

    Returns:
        A ball enclosing all results, or an indeterminate ball outside the domain.

    Raises:
        If the enclosure calculation exceeds the supported range.
    """
    return _ball_information(_LOGADDEXP, x, y, context)


def xlogy(x: _BallArgument, y: _BallArgument, *, context: Optional[BallContext] = None) raises -> Ball:
    """Compute `x * log(y)` with a zero-weight convention.

    An exact zero weight gives zero. Otherwise y must be strictly positive throughout.

    Args:
        x: The multiplier.
        y: The logarithm argument.
        context: The result precision, by default the largest operand precision.

    Returns:
        A ball enclosing all results, or an indeterminate ball outside the domain.

    Raises:
        If the enclosure calculation exceeds the supported range.
    """
    return _ball_information(_XLOGY, x, y, context)


def xlog1py(x: _BallArgument, y: _BallArgument, *, context: Optional[BallContext] = None) raises -> Ball:
    """Compute `x * log(1 + y)` while retaining small increments.

    An exact zero weight gives zero. Otherwise y must exceed -1 throughout.

    Args:
        x: The multiplier.
        y: The increment to one.
        context: The result precision, by default the largest operand precision.

    Returns:
        A ball enclosing all results, or an indeterminate ball outside the domain.

    Raises:
        If the enclosure calculation exceeds the supported range.
    """
    return _ball_information(_XLOG1PY, x, y, context)


def rel_entr(x: _BallArgument, y: _BallArgument, *, context: Optional[BallContext] = None) raises -> Ball:
    """Compute the relative entropy term `x * log(x / y)`.

    Zero x with nonnegative y gives zero. Otherwise x must be nonnegative and y
    positive.

    Args:
        x: The observed weight.
        y: The reference weight.
        context: The result precision, by default the largest operand precision.

    Returns:
        A ball enclosing all results, or an indeterminate ball outside the domain.

    Raises:
        If the enclosure calculation exceeds the supported range.
    """
    return _ball_information(_REL_ENTR, x, y, context)


def kl_div(x: _BallArgument, y: _BallArgument, *, context: Optional[BallContext] = None) raises -> Ball:
    """Compute the divergence term `x * log(x / y) - x + y`.

    Zero x with nonnegative y gives y. Otherwise x must be nonnegative and y positive.

    Args:
        x: The observed weight.
        y: The reference weight.
        context: The result precision, by default the largest operand precision.

    Returns:
        A ball enclosing all results, or an indeterminate ball outside the domain.

    Raises:
        If the enclosure calculation exceeds the supported range.
    """
    return _ball_information(_KL_DIV, x, y, context)
