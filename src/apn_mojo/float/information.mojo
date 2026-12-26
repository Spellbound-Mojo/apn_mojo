"""Probability and information functions for float operands."""

from .context import ArithmeticContext
from .value import Float
from ._arithmetic import _FloatArgument, _call_context
from ._information import _information_rounded
from ..ball._information import (
    _SOFTPLUS, _EXPIT, _LOG_EXPIT, _LOGIT, _ENTR, _LOGADDEXP, _XLOGY, _XLOG1PY, _REL_ENTR, _KL_DIV,
)


def softplus(value: _FloatArgument, *, context: Optional[ArithmeticContext] = None) raises -> Float:
    """Compute `log(1 + exp(x))` without forming a large exponential.

    The limits at negative and positive infinity are zero and positive infinity.

    Args:
        value: The real input.
        context: The output format, rounding mode, traps and precision budget.

    Returns:
        The correctly rounded result.

    Raises:
        On a trap, insufficient precision budget or exact inputs without a context.

    Examples:
        ```mojo
        from apn_mojo import ArithmeticContext, FloatFormat, float

        var ctx = ArithmeticContext(format=FloatFormat.binary64())
        print(float.softplus(0, context=ctx).to_string(digits=7))  # => 0.6931472
        ```
    """
    return Float(_rounded=_information_rounded(_SOFTPLUS, value, value, _call_context(value, context)))


def expit(value: _FloatArgument, *, context: Optional[ArithmeticContext] = None) raises -> Float:
    """Compute the logistic sigmoid `1 / (1 + exp(-x))`.

    Both zeros give one half. The limits at the infinities are zero and one.

    Args:
        value: The log odds.
        context: The output format, rounding mode, traps and precision budget.

    Returns:
        The correctly rounded result.

    Raises:
        On a trap, insufficient precision budget or exact inputs without a context.

    Examples:
        ```mojo
        from apn_mojo import ArithmeticContext, FloatFormat, float

        var ctx = ArithmeticContext(format=FloatFormat.binary64())
        print(float.expit(0, context=ctx))  # => 0.5
        ```
    """
    return Float(_rounded=_information_rounded(_EXPIT, value, value, _call_context(value, context)))


def log_expit(value: _FloatArgument, *, context: Optional[ArithmeticContext] = None) raises -> Float:
    """Compute the natural logarithm of the logistic sigmoid.

    The result approaches negative zero at positive infinity. The negative tail stays
    close to x.

    Args:
        value: The log odds.
        context: The output format, rounding mode, traps and precision budget.

    Returns:
        The correctly rounded result.

    Raises:
        On a trap, insufficient precision budget or exact inputs without a context.

    Examples:
        ```mojo
        from apn_mojo import ArithmeticContext, FloatFormat, float

        var ctx = ArithmeticContext(format=FloatFormat.binary64())
        print(float.log_expit(100, context=ctx).to_string(digits=4))  # => -3.720e-44
        ```
    """
    return Float(_rounded=_information_rounded(_LOG_EXPIT, value, value, _call_context(value, context)))


def logit(value: _FloatArgument, *, context: Optional[ArithmeticContext] = None) raises -> Float:
    """Compute the log odds `log(x / (1 - x))`.

    Zero and one signal divide-by-zero and give signed infinities. Outside the unit
    interval the result is invalid.

    Args:
        value: The probability.
        context: The output format, rounding mode, traps and precision budget.

    Returns:
        The correctly rounded result.

    Raises:
        On a trap, insufficient precision budget or exact inputs without a context.

    Examples:
        ```mojo
        from apn_mojo import ArithmeticContext, FloatFormat, Rational, float

        var ctx = ArithmeticContext(format=FloatFormat.binary64())
        print(float.logit(Rational(1, 2), context=ctx))  # => 0.0
        ```
    """
    return Float(_rounded=_information_rounded(_LOGIT, value, value, _call_context(value, context)))


def entr(value: _FloatArgument, *, context: Optional[ArithmeticContext] = None) raises -> Float:
    """Compute the entropy contribution `-x * log(x)`.

    Zero contributes zero. Negative inputs and positive infinity give negative infinity.

    Args:
        value: The nonnegative weight.
        context: The output format, rounding mode, traps and precision budget.

    Returns:
        The correctly rounded result.

    Raises:
        On a trap, insufficient precision budget or exact inputs without a context.

    Examples:
        ```mojo
        from apn_mojo import ArithmeticContext, FloatFormat, float

        var ctx = ArithmeticContext(format=FloatFormat.binary64())
        print(float.entr(0, context=ctx), float.entr(1, context=ctx))  # => 0.0 0.0
        ```
    """
    return Float(_rounded=_information_rounded(_ENTR, value, value, _call_context(value, context)))


def logaddexp(x: _FloatArgument, y: _FloatArgument, *, context: Optional[ArithmeticContext] = None) raises -> Float:
    """Compute `log(exp(x) + exp(y))` in log space.

    Negative infinity contributes zero to the sum. Positive infinity gives positive
    infinity.

    Args:
        x: The first log weight.
        y: The second log weight.
        context: The output format, rounding mode, traps and precision budget.

    Returns:
        The correctly rounded result.

    Raises:
        On a trap, insufficient precision budget or exact inputs without a context.

    Examples:
        ```mojo
        from apn_mojo import ArithmeticContext, FloatFormat, float

        var ctx = ArithmeticContext(format=FloatFormat.binary64())
        print(float.logaddexp(0, 0, context=ctx).to_string(digits=7))  # => 0.6931472
        ```
    """
    return Float(_rounded=_information_rounded(_LOGADDEXP, x, y, _call_context(x, y, context)))


def xlogy(x: _FloatArgument, y: _FloatArgument, *, context: Optional[ArithmeticContext] = None) raises -> Float:
    """Compute `x * log(y)` with a zero-weight convention.

    A zero weight gives zero unless y is NaN. Otherwise zero y signals divide-by-zero
    and negative y is invalid.

    Args:
        x: The multiplier.
        y: The logarithm argument.
        context: The output format, rounding mode, traps and precision budget.

    Returns:
        The correctly rounded result.

    Raises:
        On a trap, insufficient precision budget or exact inputs without a context.

    Examples:
        ```mojo
        from apn_mojo import ArithmeticContext, FloatFormat, float

        var ctx = ArithmeticContext(format=FloatFormat.binary64())
        print(float.xlogy(0, 0, context=ctx))  # => 0.0
        ```
    """
    return Float(_rounded=_information_rounded(_XLOGY, x, y, _call_context(x, y, context)))


def xlog1py(x: _FloatArgument, y: _FloatArgument, *, context: Optional[ArithmeticContext] = None) raises -> Float:
    """Compute `x * log(1 + y)` while retaining small increments.

    A zero weight gives zero unless y is NaN. Otherwise y equal to -1 signals divide-by-
    zero and y below -1 is invalid.

    Args:
        x: The multiplier.
        y: The increment to one.
        context: The output format, rounding mode, traps and precision budget.

    Returns:
        The correctly rounded result.

    Raises:
        On a trap, insufficient precision budget or exact inputs without a context.

    Examples:
        ```mojo
        from apn_mojo import ArithmeticContext, FloatFormat, float

        var ctx = ArithmeticContext(format=FloatFormat.binary64())
        print(float.xlog1py(0, -1, context=ctx))  # => 0.0
        ```
    """
    return Float(_rounded=_information_rounded(_XLOG1PY, x, y, _call_context(x, y, context)))


def rel_entr(x: _FloatArgument, y: _FloatArgument, *, context: Optional[ArithmeticContext] = None) raises -> Float:
    """Compute the relative entropy term `x * log(x / y)`.

    Zero x with nonnegative y gives zero. Other finite inputs outside the positive
    quadrant give positive infinity.

    Args:
        x: The observed weight.
        y: The reference weight.
        context: The output format, rounding mode, traps and precision budget.

    Returns:
        The correctly rounded result.

    Raises:
        On a trap, insufficient precision budget or exact inputs without a context.

    Examples:
        ```mojo
        from apn_mojo import ArithmeticContext, FloatFormat, float

        var ctx = ArithmeticContext(format=FloatFormat.binary64())
        print(float.rel_entr(2, 2, context=ctx))  # => 0.0
        ```
    """
    return Float(_rounded=_information_rounded(_REL_ENTR, x, y, _call_context(x, y, context)))


def kl_div(x: _FloatArgument, y: _FloatArgument, *, context: Optional[ArithmeticContext] = None) raises -> Float:
    """Compute the divergence term `x * log(x / y) - x + y`.

    Zero x with nonnegative y gives y. Other finite inputs outside the positive quadrant
    give positive infinity.

    Args:
        x: The observed weight.
        y: The reference weight.
        context: The output format, rounding mode, traps and precision budget.

    Returns:
        The correctly rounded result.

    Raises:
        On a trap, insufficient precision budget or exact inputs without a context.

    Examples:
        ```mojo
        from apn_mojo import ArithmeticContext, FloatFormat, float

        var ctx = ArithmeticContext(format=FloatFormat.binary64())
        print(float.kl_div(2, 2, context=ctx))  # => 0.0
        ```
    """
    return Float(_rounded=_information_rounded(_KL_DIV, x, y, _call_context(x, y, context)))
