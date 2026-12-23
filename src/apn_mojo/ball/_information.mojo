"""Shared enclosures for real probability and information functions.

The Float rounding driver calls these kernels at increasing precision. A
Ball call keeps the uncertainty of its inputs and rounds the final enclosure.
"""

from ..integer.value import Integer
from ..float.value import Float
from ..float.context import FloatFormat
from ..float._rounding import _is_power_of_two
from .context import BallContext, _ball_budget
from .value import Ball, _BallArgument, _FINITE, _INDETERMINATE, _UNBOUNDED
from ._radius import _Radius
from ._arithmetic import _working, _rounded_ball, _negate, _hull, _is_exact_zero
from ._functions import _monotone_by
from ._kernels import _LOG, _LOG1P, _EXP
from ._special import _add, _sub, _mul, _div, _div_n, _one, _scaled, _fn, _magnitude

comptime _SOFTPLUS = 0
comptime _EXPIT = 1
comptime _LOG_EXPIT = 2
comptime _LOGIT = 3
comptime _ENTR = 4
comptime _LOGADDEXP = 5
comptime _XLOGY = 6
comptime _XLOG1PY = 7
comptime _REL_ENTR = 8
comptime _KL_DIV = 9


def _operand(x: _BallArgument, w: Int) raises -> Ball:
    # Preserve every bit of a dyadic input, especially when x and y nearly
    # cancel. Only a non-dyadic rational needs a new enclosure on each retry.
    if x.radius.is_zero() and not _is_power_of_two(x.midpoint.value.denominator):
        return Ball(x.midpoint, precision=w)
    return x.ball()


def _exp_tail(gap: Ball, w: Int) raises -> Ball:
    """exp(-gap) for a nonnegative gap, including gaps beyond exp's range."""
    if not gap.is_finite() or (gap._midpoint._exponent >= 62 and gap.certainly_ge(Integer(1) << 62)):
        return Ball(_midpoint=Float(0), _radius=_Radius.power_of_two(FloatFormat.DEFAULT_EMIN), _kind=_FINITE)
    return _fn(_EXP, _negate(gap), w)


def _log_increment(x: Ball, w: Int) raises -> Ball:
    # For |x| < 1/2 the error in replacing log1p(x) by x is below x**2.
    # This avoids building a fixed-point 1 + x across a huge exponent gap.
    if x.is_finite():
        var size = _magnitude(x)
        if size.exponent < -w:
            return Ball(_midpoint=x._midpoint, _radius=x._radius.add(size.multiply(size)), _kind=_FINITE)
    return _fn(_LOG1P, x, w)


def _logistic_point(code: Int, x: Float, n: Int, w: Int, budget: Int) raises -> Ball:
    var a = Ball(x)
    var one = _one(w)
    if code == _LOGIT:
        if x <= 0 or x >= 1:
            return Ball.indeterminate(w)
        # Near 1/2 form the small numerator before taking the logarithm.
        if x._exponent == 0 or x._exponent == -1:
            var diff = _sub(_scaled(a, 1, a.precision()), one, w)
            return _log_increment(_div(diff, _sub(one, a, w), w), w)
        return _sub(_fn(_LOG, a, w), _log_increment(_negate(a), w), w)
    var e = _exp_tail(Ball(abs(x)), w)
    if code == _EXPIT:
        return _div(e if x._negative else one, _add(one, e, w), w)
    var tail = _log_increment(e, w)
    if code == _LOG_EXPIT:
        return _sub(a, tail, w) if x._negative else _negate(tail)
    return tail if x._negative else _add(a, tail, w)


def _log_sum(x: Float, y: Float, w: Int) raises -> Ball:
    var base = Ball(x if x >= y else y)
    var other = Ball(y if x >= y else x)
    var gap = _sub(base, other, w)
    return _add(base, _log_increment(_exp_tail(gap, w), w), w)


def _entropy(x: Ball, w: Int) raises -> Ball:
    if not x.certainly_nonnegative():
        return Ball.indeterminate(w)
    if x.certainly_positive():
        return _negate(_mul(x, _fn(_LOG, x, w), w))
    var high = x._exact_upper()
    if high.is_zero():
        return Ball(0, precision=w)
    # The interval starts at zero. The minimum is at an endpoint, the
    # maximum at min(high, 1/e). Use the global maximum if high could pass it.
    var end = _negate(_mul(Ball(high), _fn(_LOG, Ball(high), w), w))
    if not end.is_finite():
        return Ball.unbounded(w)
    var top = end._exact_upper() if high._exponent <= -2 else _fn(_EXP, Ball(-1), w)._exact_upper()
    return _hull(end._exact_lower() if high > 1 else Float(0), top, w)


def _small_kl(delta: Ball, t: Ball, k: Int, w: Int) raises -> Ball:
    """For t = (x-y)/y and |t| <= 2**-k, factor the double zero out of KL.

    KL = delta * t * sum((-t)**j / ((j+1)*(j+2)), j >= 0).
    The omitted tail after m terms is bounded by 2**(1-k*m) for k >= 1.
    """
    var m = 1 + (w + 4) // k
    var acc = Ball(_midpoint=Float(0), _radius=_Radius.power_of_two(1 - k * m), _kind=_FINITE)
    var one = _one(w)
    for j in range(m, 0, -1):
        var c = _div_n(one, Integer(j) * Integer(j + 1), w)
        acc = _sub(c, _mul(t, acc, w), w)
    return _mul(delta, _mul(t, acc, w), w)


def _relative(x: Ball, y: Ball, kl: Bool, w: Int) raises -> Ball:
    if x.is_exact() and x._midpoint.is_zero() and y.certainly_nonnegative():
        return y if kl else x
    if not x.certainly_nonnegative() or not y.certainly_positive():
        return Ball.indeterminate(w)
    var delta = _sub(x, y, w)
    if delta.is_exact() and delta._midpoint.is_zero():
        return delta
    if not x.certainly_positive():
        # This identity keeps the continuous extension at x = 0.
        var value = _sub(_negate(_entropy(x, w)), _mul(x, _fn(_LOG, y, w), w), w)
        return _sub(value, delta, w) if kl else value
    var log_ratio: Ball
    if abs(x._midpoint._exponent - y._midpoint._exponent) <= 1:
        var t = _div(delta, y, w)
        if t.is_finite() and _magnitude(t).exponent <= -1:
            var k = -_magnitude(t).exponent
            if kl and k >= 8:
                return _small_kl(delta, t, k, w)
            log_ratio = _log_increment(t, w)
        else:
            log_ratio = _sub(_fn(_LOG, x, w), _fn(_LOG, y, w), w)
    else:
        log_ratio = _sub(_fn(_LOG, x, w), _fn(_LOG, y, w), w)
    var rel = _mul(x, log_ratio, w)
    return _sub(rel, delta, w) if kl else rel


def _information(code: Int, x: Ball, y: Ball, w: Int, budget: Int) raises -> Ball:
    if code <= _LOGIT:
        return _monotone_by[_logistic_point](code, x, 0, w, budget, True)
    if code == _ENTR:
        return _entropy(x, w)
    if code == _LOGADDEXP:
        if x.is_exact() and y.is_exact():
            return _log_sum(x._midpoint, y._midpoint, w)
        var low = _log_sum(x._exact_lower(), y._exact_lower(), w)
        var high = _log_sum(x._exact_upper(), y._exact_upper(), w)
        if not low.is_finite() or not high.is_finite():
            return Ball.unbounded(w)
        return _hull(low._exact_lower(), high._exact_upper(), w)
    if code == _XLOGY or code == _XLOG1PY:
        if x.is_exact() and x._midpoint.is_zero():
            return Ball(0, precision=w)
        var logarithm = _fn(_LOG, y, w) if code == _XLOGY else _log_increment(y, w)
        return _mul(x, logarithm, w)
    return _relative(x, y, code == _KL_DIV, w)


def _ball_information(
    code: Int, x: _BallArgument, y: _BallArgument, context: Optional[BallContext],
) raises -> Ball:
    var p = _working(context, x.precision, y.precision)
    if x.kind == _INDETERMINATE or y.kind == _INDETERMINATE:
        return Ball.indeterminate(p)
    if x.kind == _UNBOUNDED or y.kind == _UNBOUNDED:
        if code == _EXPIT:
            return Ball.from_interval(0, 1, precision=p)
        if code == _SOFTPLUS or code == _LOG_EXPIT or code == _LOGADDEXP:
            return Ball.unbounded(p)
        if code == _XLOGY or code == _XLOG1PY:
            if _is_exact_zero(x):
                return Ball(0, precision=p)
            if y.kind == _FINITE:
                var arg = _operand(y, p + 16)
                if arg.certainly_gt(Integer(0 if code == _XLOGY else -1)):
                    if arg.is_exact() and arg._midpoint == Integer(1 if code == _XLOGY else 0):
                        return Ball(0, precision=p)
                    return Ball.unbounded(p)
        return Ball.indeterminate(p)
    var w = p + 16
    var a = _operand(x, w)
    var b = a if code <= _ENTR else _operand(y, w)
    var result = _information(code, a, b, w, _ball_budget(context, p))
    return _rounded_ball(_BallArgument(result), p)
