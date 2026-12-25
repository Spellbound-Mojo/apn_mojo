"""Certified dot product for the hypergeometric series.

The fixed-point sum follows Arb's arb_dot (Johansson, "Faster
arbitrary-precision dot product and matrix multiplication", ARITH 26, 2019).
"""

from std.collections import Array
from ..float.context import FloatFormat
from ..float.value import Float
from ..integer._limbs import _limb_slice, _add_one, _absolute_difference, _multiply_limbs
from .value import Ball, _FINITE
from ._arithmetic import _plain, _ball_product_radius, _ball_sum, _ball_product
from ._medium import _fixed_ball, _fixed_from_float


# Sixteen limbs keep every product in the allocation-free Integer base case.
comptime _INPUT_LIMBS = 16
comptime _MAX_BITS = 64 * _INPUT_LIMBS
comptime _DOT_LIMBS = 2 * _INPUT_LIMBS + 2  # full product, guard, carry


@always_inline
def _load(x: Float, target: MutSpan[UInt64, _]) -> ImmSpan[UInt64, origin_of(target.origin)]:
    var small = x._significand._inline_words()
    var words = x._significand._words_span(small)
    # The significand is normalized and unshifted. Pack complete pairs,
    # then zero-extend a single remaining word.
    var out_limbs = _limb_slice(target, 0, (len(words) + 1) >> 1)
    var pairs = len(words) // 2
    for i in range(pairs):
        out_limbs[i] = UInt64(words[2 * i]) | (UInt64(words[2 * i + 1]) << 32)
    if len(words) & 1:
        out_limbs[pairs] = UInt64(words[2 * pairs])
    return out_limbs.as_imm()


def _dot_place(
    x: Float, y: Float, unit: Int, target: MutSpan[UInt64, _],
) raises -> UInt64:
    """Add floor(abs(x*y) / 2**unit) and return one if the division lost bits."""
    var e = x._exponent + y._exponent
    if e <= unit:
        return 1
    # Subtract only when the exponent gap fits the accumulator window.
    var shift = e - unit - x.precision() - y.precision()
    var product = Array[UInt64, 2 * _INPUT_LIMBS](uninitialized=True)
    var n: Int
    if x.precision() <= 64 and y.precision() <= 64:
        var value = UInt128(x._significand._low_magnitude()) * UInt128(y._significand._low_magnitude())
        product[0] = UInt64(value)
        product[1] = UInt64(value >> 64)
        n = 1 + Int(product[1] != 0)
    else:
        var left = Array[UInt64, _INPUT_LIMBS](uninitialized=True)
        var right = Array[UInt64, _INPUT_LIMBS](uninitialized=True)
        n = _multiply_limbs(_load(x, Span(left)), _load(y, Span(right)), Span(product))

    # Align and add in one pass. Even below the unit, high bits of a
    # shifted limb pass into the next limb. Only discarded low bits count.
    var start = shift >> 6
    var offset = UInt128(shift & 63)
    var carry = UInt64(0)
    var lost = False
    for i in range(n):
        var word = (UInt128(product[i]) << offset) + UInt128(carry)
        var pos = start + i
        if pos < 0:
            lost = lost or UInt64(word) != 0
        else:
            word += UInt128(target[pos])
            target[pos] = UInt64(word)
        carry = UInt64(word >> 64)
    if carry:
        # e > unit implies start + n >= 0. The product fits below the
        # carry limb, so start + n is at most len(target) - 1.
        var at = start + n
        _ = _add_one(_limb_slice(target, at, len(target)), carry)
    return UInt64(lost)


def _ball_dot(initial: Ball, xs: List[Ball], ys: List[Ball], bits: Int) raises -> Ball:
    """Enclose initial + sum_i xs[i] ys[i] for equal-length lists.

    Keep a full product of two bits-precision inputs plus 64 guard bits
    below the largest exponent. Each aligned magnitude is strictly below
    2**width. Including initial, at most 2**63 terms enter either sum,
    so one extra limb suffices. The radius covers input uncertainty, any
    discarded fractions of a unit and the final nearest-even rounding.
    """
    var usable = bits >= 2 and bits <= _MAX_BITS and initial._kind == _FINITE
    var top = Int.min
    if usable and initial._midpoint._kind == 1:
        usable = initial.precision() <= _MAX_BITS
        top = initial._midpoint._exponent
    for i in range(len(xs)):
        if not usable:
            break
        if not _plain(xs[i], ys[i]) or xs[i].precision() > _MAX_BITS or ys[i].precision() > _MAX_BITS:
            usable = False
            break
        top = max(top, xs[i]._midpoint._exponent + ys[i]._midpoint._exponent)
    var width = 2 * bits + 64 if usable else 0
    # _fixed_ball builds a normalized Float directly. Its unit and even
    # a rounded carry out of the entire sum must fit the default format.
    if not usable or top < FloatFormat.DEFAULT_EMIN + width or top > FloatFormat.DEFAULT_EMAX - 64:
        var total = initial
        for i in range(len(xs)):
            total = _ball_sum(total, _ball_product(xs[i], ys[i], bits), False, bits)
        return total^
    var unit = top - width
    var limbs = ((width + 63) >> 6) + 1
    var pos = Array[UInt64, _DOT_LIMBS](fill=0)
    var neg = Array[UInt64, _DOT_LIMBS](fill=0)
    var positive = _limb_slice(Span(pos), 0, limbs)
    var negative = _limb_slice(Span(neg), 0, limbs)
    var lost = UInt64(0)
    var radius = initial._radius
    ref m = initial._midpoint
    if m._kind == 1:
        var target = negative if m._negative else positive
        lost += UInt64(m._exponent <= unit or _fixed_from_float(m, target, limbs, -unit))
    for i in range(len(xs)):
        ref x = xs[i]._midpoint
        ref y = ys[i]._midpoint
        var target = negative if x._negative != y._negative else positive
        lost += _dot_place(x, y, unit, target)
        radius = radius.add(_ball_product_radius(xs[i], ys[i]))
    var sign = _absolute_difference(positive, negative, limbs)
    return _fixed_ball(positive, limbs, 0, sign, unit, lost, radius, bits)
