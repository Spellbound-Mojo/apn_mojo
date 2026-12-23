"""Exact cases, exceptional values and certified rounding for log-space math."""

from ..integer.value import Integer
from ..ball.value import Ball, _BallArgument
from ..ball._arithmetic import _directed
from ..ball._certified import _Enclosure, _round_certified, _round_near
from ..ball._information import (
    _ball_information, _SOFTPLUS, _EXPIT, _LOG_EXPIT, _LOGIT, _ENTR,
    _LOGADDEXP, _XLOGY, _XLOG1PY, _REL_ENTR, _KL_DIV,
)
from ..ball.context import BallContext
from .value import Float
from .context import ArithmeticContext, _exact_context
from ._arithmetic import _FloatArgument, _float_operation
from ._rounding import _RoundedBinary, _inexact_error, _round_ratio, _is_power_of_two
from ._elementary import (
    _special, _invalid, _exactly, _exact_float, _unit, _scaled_down, _underflow, _times_ln2, _below,
)
from ._special import _power_of_two


@fieldwise_init
struct _InformationKernel(_Enclosure):
    var code: Int
    var x: _FloatArgument
    var y: _FloatArgument

    def enclosure(self, precision: Int) raises -> Ball:
        return _ball_information(
            self.code, _BallArgument(_number=self.x), _BallArgument(_number=self.y),
            Optional[BallContext](BallContext(precision)),
        )

    def describe(self) raises -> String:
        var names: List[String] = [
            "softplus", "expit", "log_expit", "logit", "entr",
            "logaddexp", "xlogy", "xlog1py", "rel_entr", "kl_div",
        ]
        return names[self.code]


def _log_product_case(
    code: Int, x: _FloatArgument, y: _FloatArgument, target: ArithmeticContext,
) raises -> Optional[_RoundedBinary]:
    if x.value.kind == 0:
        return _special(0, False, 0, target)
    var shifted = code == _XLOG1PY
    var pole = _unit(True)._compare_input(y.value) if shifted else Float(0)._compare_input(y.value)
    if pole > 0:
        return _invalid(target)
    if pole == 0:
        return _special(2, not x.value.negative, 8, target)
    var root = Float(0)._compare_input(y.value) if shifted else _unit(False)._compare_input(y.value)
    if root == 0:
        if x.value.kind == 2:
            return _invalid(target)
        return _special(0, x.value.negative != (shifted and y.value.negative), 0, target)
    if x.value.kind == 2 or y.value.kind == 2:
        return _special(2, x.value.negative != (root > 0), 0, target)
    if not target.format()._is_exact():
        var dy = _exact_float(y)
        if not shifted:
            if not dy or dy.value()._exponent < 0 or dy.value()._exponent > 1:
                return None
            dy = Float(_rounded=_float_operation(y, Integer(1), 1, _exact_context()))
        if dy and dy.value()._exponent < -target.format().precision() - 4 and _exact_float(x):
            # For |d| < 1/2, 0 < d - log1p(d) < d**2.
            var xy = Float(_rounded=_float_operation(x, dy.value(), 2, _exact_context()))
            return _round_near(xy, x.value.negative, xy._exponent + dy.value()._exponent, target)
    return None


def _close_weights(
    code: Int, x: Float, y: Float, target: ArithmeticContext,
) raises -> Optional[_RoundedBinary]:
    """Decide a perturbation smaller than a working-precision ulp.

    With d = x - y and |d/y| < 1/2 the positive KL term is below
    d**2/y. Its leading term d**2/(2y) has a relative correction smaller
    than |d/y|, with sign opposite d. Expanding around x instead gives
    d**2/(2x) and a correction of the same sign as d, below 2|d/x|.
    """
    if abs(x._exponent - y._exponent) > 1 or target.format()._is_exact():
        return None
    var p = target.format().precision()
    if max(x.precision(), y.precision()) < p:
        return None
    var d = Float(_rounded=_float_operation(x, y, 1, _exact_context()))
    var scale = d._exponent - y._exponent + 1
    if scale > -p - 3:
        return None
    if code == _REL_ENTR:
        return _round_near(d, True, d._exponent + scale, target)
    var around_y = _is_power_of_two(y._significand)
    if not around_y and not _is_power_of_two(x._significand):
        return None
    var base = y if around_y else x
    var ratio = Float(_rounded=_float_operation(d, base, 3, _exact_context()))
    var square = Float(_rounded=_float_operation(d, ratio, 2, _exact_context()))
    var lead = Float(_rounded=_float_operation(square, Integer(2), 3, _exact_context()))
    var upward = d._negative if around_y else not d._negative
    return _round_near(lead, upward, lead._exponent + ratio._exponent + 1, target)


def _divergence_case(
    code: Int, x: _FloatArgument, y: _FloatArgument, target: ArithmeticContext,
) raises -> Optional[_RoundedBinary]:
    var a = x.value
    var b = y.value
    if (a.negative and a.kind != 0) or (b.negative and b.kind != 0):
        return _special(2, False, 0, target)
    if a.kind == 0:
        if code == _REL_ENTR or b.kind == 0:
            return _special(0, False, 0, target)
        return Float._rounded_input(b, target)
    if a.kind == 2 and b.kind == 2:
        return _invalid(target)
    if b.kind == 0 or a.kind == 2:
        return _special(2, False, 0, target)
    if b.kind == 2:
        return _special(2, code == _REL_ENTR, 0, target)
    # Non-dyadic inputs are reduced Rational values. Compare dyadics at
    # their original scales without expanding a huge power of two.
    var point = _exact_float(x)
    if point:
        if point.value()._compare_input(b) == 0:
            return _special(0, False, 0, target)
        var other = _exact_float(y)
        if other:
            return _close_weights(code, point.value(), other.value(), target)
    elif a.scale == b.scale and a.numerator == b.numerator and a.denominator == b.denominator:
        return _special(0, False, 0, target)
    return None


def _logistic_tail(
    code: Int, x: _FloatArgument, target: ArithmeticContext,
) raises -> Optional[_RoundedBinary]:
    # expit is 1/4-Lipschitz. In the tails each correction is positive
    # and strictly smaller than exp(-|x|) < 2**(-1.4426 |x|).
    var point = _exact_float(x)
    # A lower bound on the magnitude also suffices for the exponential
    # tail of a rational input. Only a dyadic base can use _round_near.
    var a = point.value() if point else Float(_rounded=Float._rounded_input(
        x.value, _directed(64, x.value.negative),
    ))
    if a._exponent <= 0:
        if code == _EXPIT:
            return _round_near(_power_of_two(False, 0), not a._negative, a._exponent - 1, target)
        return None
    var tiny = -_scaled_down(a, 14426, 10000)
    if code == _EXPIT and not a._negative:
        return _round_near(_unit(False), False, tiny, target)
    if (code == _SOFTPLUS and not a._negative) or (code == _LOG_EXPIT and a._negative):
        if point:
            return _round_near(a, code == _SOFTPLUS, tiny, target)
        return None
    if tiny <= target.format().emin() - 2 or (
        a._exponent >= 62 and _below(-abs(a), _times_ln2(target.format().emin() - 2, True))
    ):
        return _underflow(code == _LOG_EXPIT, target)
    return None


def _log_sum_tail(
    x: _FloatArgument, y: _FloatArgument, target: ArithmeticContext,
) raises -> Optional[_RoundedBinary]:
    # Only the larger input has to be dyadic.
    var left = _exact_float(x)
    if left and left.value()._compare_input(y.value) >= 0:
        return _log_sum_correction(left.value(), y, target)
    var right = _exact_float(y)
    if right and right.value()._compare_input(x.value) > 0:
        return _log_sum_correction(right.value(), x, target)
    return None


def _log_sum_correction(
    base: Float, other: _FloatArgument, target: ArithmeticContext, extra_bits: Int = 0,
) raises -> Optional[_RoundedBinary]:
    """Bound the positive increment from at most 2**extra_bits terms <= other <= base."""
    if not base.is_zero():
        # Even a tie contributes less than log(2**63) < 64 in total.
        var near = _round_near(base, True, 0 if not extra_bits else 6, target)
        if near:
            return near.take()
    # Round the difference downward. Rounding either input first can
    # erase the gap when both have a large common offset.
    var gap = Float(_rounded=_float_operation(base, other, 1, _directed(64, False)))
    if gap.is_zero() or gap._negative or gap._exponent <= 0:
        return None
    # log(1 + t) < t for t > 0. The downward gap and 1.4426 < log2(e)
    # give an upper bound even when the small exponentials underflow.
    var tiny = extra_bits - _scaled_down(gap, 14426, 10000)
    if base.is_zero():
        var limit = Int128(target.format().emin()) - 2
        if Int128(tiny) <= limit:
            return _underflow(False, target)
        # _scaled_down saturates at 2**62. Compare against ln(2) directly
        # for the wide default exponent range.
        var bound = limit - Int128(extra_bits)
        if gap._exponent >= 62 and bound >= Int128(Int.min) and _below(-gap, _times_ln2(Int(bound), True)):
            return _underflow(False, target)
        return None
    return _round_near(base, True, tiny, target)


def _information_rounded(
    code: Int, x: _FloatArgument, y: _FloatArgument, target: ArithmeticContext,
) raises -> _RoundedBinary:
    var a = x.value
    var b = y.value
    if a.kind == 3 or b.kind == 3:
        return _special(3, False, 0, target)
    if code == _LOGADDEXP:
        if a.kind == 2:
            return Float._rounded_input(b, target) if a.negative else _special(2, False, 0, target)
        if b.kind == 2:
            return Float._rounded_input(a, target) if b.negative else _special(2, False, 0, target)
        if a.kind == 0 or b.kind == 0:
            var value = y if a.kind == 0 else x
            return _information_rounded(_SOFTPLUS, value, value, target)
        if not target.format()._is_exact():
            var close = _log_sum_tail(x, y, target)
            if close:
                return close.take()
    elif code == _XLOGY or code == _XLOG1PY:
        var result = _log_product_case(code, x, y, target)
        if result:
            return result.take()
    elif code == _REL_ENTR or code == _KL_DIV:
        var result = _divergence_case(code, x, y, target)
        if result:
            return result.take()
    elif code == _ENTR:
        if a.kind == 0 or _unit(False)._compare_input(a) == 0:
            return _special(0, False, 0, target)
        if a.negative or a.kind == 2:
            return _special(2, True, 0, target)
        var point = _exact_float(x)
        if point and abs(point.value()._exponent) <= 1 and not target.format()._is_exact():
            # For |d| < 1/2, entr(1+d) lies strictly between -d-d**2 and -d.
            var d = Float(_rounded=_float_operation(x, Integer(1), 1, _exact_context()))
            if d._exponent < 0:
                var near = _round_near(-d, False, 2 * d._exponent, target)
                if near:
                    return near.take()
    elif code == _LOGIT:
        if a.kind == 0:
            return _special(2, True, 8, target)
        var order = _unit(False)._compare_input(a)
        if a.negative or order < 0:
            return _invalid(target)
        if order == 0:
            return _special(2, False, 8, target)
        var half = _power_of_two(False, 0)
        if half._compare_input(a) == 0:
            return _special(0, False, 0, target)
        var point = _exact_float(x)
        if point and point.value()._exponent >= -1 and not target.format()._is_exact():
            # logit(1/2 + d) = 2 atanh(2d). For |d| < 1/4 the
            # correction to 4d has the sign of d and is below 8|d|**3.
            var d = Float(_rounded=_float_operation(x, half, 1, _exact_context()))
            if d._exponent <= -2:
                var lead = Float(_rounded=_float_operation(d, Integer(4), 2, _exact_context()))
                var near = _round_near(lead, not d._negative, 3 * d._exponent + 3, target)
                if near:
                    return near.take()
    elif a.kind == 2:
        if code == _EXPIT:
            return _exactly(Integer(0 if a.negative else 1), target)
        if code == _LOG_EXPIT:
            return _special(2 if a.negative else 0, True, 0, target)
        return _special(0 if a.negative else 2, False, 0, target)
    elif a.kind == 0:
        if code == _EXPIT:
            return _round_ratio(Integer(1), Integer(2), target)
    elif not target.format()._is_exact():
        var near = _logistic_tail(code, x, target)
        if near:
            return near.take()
    if target.format()._is_exact():
        raise _inexact_error("probability or information function")
    return _round_certified(_InformationKernel(code, x, y), target)
