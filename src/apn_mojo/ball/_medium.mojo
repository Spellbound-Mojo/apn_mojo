"""Medium-precision kernels: exp, expm1, log, atan, sin and cos of a finite
Float up to 4608 bits, by the method of F. Johansson, "Efficient
implementation of elementary functions in the medium-precision range",
ARITH 22, 2015.

Values are fixed-point numbers of whole 64-bit limbs in stack buffers, at
the target precision plus a few bits. An argument is reduced modulo ln 2 or
pi/4 against a stored constant, then by one table lookup on its top 8 bits
(up to 512 bits) or two on 5 bits each (up to 4608 bits); the rest takes a
Taylor series by rectangular splitting (`_series_sum`) whose coefficients
are integers over denominators shared by groups of terms, so a term costs
one word multiply-add. The error is one count of units in the last limb,
raised at each step by the bound derived there, and becomes the ball's
radius.

Each kernel returns None where it does not apply (beyond the tables, tiny
or huge arguments, or a sine or cosine that cancels), and the general
kernels take over."""

from std.bit import count_leading_zeros, byte_swap
from std.memory import bitcast
from std.os import abort
from std.collections import Array
from std.builtin.globals import global_constant
from std.builtin.builtin_slice import ContiguousSlice
from ..integer.value import Integer, _division_result
from ..integer.number_theory import isqrt
from ..integer._division import _divide_ranges, _load_limbs
from ..integer._limbs import (
    _limb_slice, _used, _add_limbs, _subtract_limbs, _compare, _absolute_difference,
    _subtract_one, _multiply_limb_into, _subtract_mul_limbs, _multiply_by_limb,
    _multiply_full, _divide_normalized, _divide_limbs_by_limb, _shift_left_limbs, _shift_right_limbs,
)
from ..float.value import Float
from ..float.context import ArithmeticContext, FloatFormat
from ..float._rounding import _round_ratio, _RoundedBinary, _rounded_direction
from ..float.status import NumericStatus
from ._radius import _Radius, _up
from .value import Ball, _FINITE
from ._arithmetic import _from_record
from ._tables import (
    _SHORT_LIMBS, _LONG_LIMBS, _EXP_SHORT, _EXP_LONG_COARSE, _EXP_LONG_FINE, _LOG_SHORT_COARSE, _LOG_SHORT_FINE, _LOG_LONG_COARSE,
    _LOG_LONG_FINE, _ATAN_SHORT, _ATAN_LONG_COARSE, _ATAN_LONG_FINE, _SIN_COS_SHORT, _SIN_COS_LONG_COARSE, _SIN_COS_LONG_FINE,
    _LN2_VALUE, _QUARTER_PI_VALUE, _HALF_PI_MINUS_ONE_VALUE, _FACTORIAL_NUMER, _FACTORIAL_DENOM, _FACTORIAL_SIZE,
    _ODD_NUMER, _ODD_DENOM, _ODD_SIZE, _RECIPROCAL_FACTORIAL_BITS,
)

comptime _SHORT_PREC = 64 * _SHORT_LIMBS
comptime _LONG_PREC = 64 * _LONG_LIMBS
comptime _SCRATCH = 27 * _LONG_LIMBS
"""At most 600 Taylor terms, so the even block size is at most 26.
Allow one extra row for the zeroth power. Reduction and table products
reuse this storage outside the series evaluation."""


# ---------------------------------------------------------------- the tables


@always_inline
def _hex_limb(table: StaticString, at: Int) -> UInt64:
    """The word written by the 16 hex digits at `at`: nibbles by
    `(c & 15) + 9 (c >> 6)`, paired into bytes, most significant first."""
    var data = table.as_bytes()
    if at < 0 or at > len(data) - 16:
        abort("Internal function table index out of bounds.")
    # SAFETY: all 16 bytes lie in the same borrow. The load requires no alignment.
    var c = data.unsafe_ptr().unsafe_offset(at).unsafe_load[width=16, alignment=1]()
    var nibbles = (c & 15) + (c >> 6) * 9
    var halves = nibbles.deinterleave()
    var bytes = (halves[0] << 4) | halves[1]
    return byte_swap(bitcast[DType.uint64, 1](bytes))


def _read_limbs(table: StaticString, entry: Int, limbs: Int, count: Int, target: MutSpan[UInt64, _]):
    """The top `count` limbs of entry `entry`, of `limbs` limbs, into
    target[0, count): `floor(f 2**(64 count))` of the entry's value f."""
    var dest = _limb_slice(target, 0, count)
    var start = 16 * limbs * entry
    for j in range(count):
        dest[count - 1 - j] = _hex_limb(table, start + 16 * j)


def _table_words[table: StaticString, n: Int, digits: Int = 16]() -> Array[UInt64, n]:
    """Decode a generated coefficient table once at compile time. The larger
    function tables only need a few words per call and stay in hex."""
    comptime assert len(table.as_bytes()) == n * digits
    var words = Array[UInt64, n](fill=0)
    var data = table.as_bytes()
    for i in range(n):
        var value = UInt64(0)
        for j in range(digits):
            var c = UInt64(data[digits * i + j])
            value = (value << 4) | ((c & 15) + 9 * (c >> 6))
        words[i] = value
    return words^


comptime _FACT_NUM = _table_words[_FACTORIAL_NUMER, _FACTORIAL_SIZE]()
comptime _FACT_DEN = _table_words[_FACTORIAL_DENOM, _FACTORIAL_SIZE]()
comptime _ODD_NUM = _table_words[_ODD_NUMER, _ODD_SIZE]()
comptime _ODD_DEN = _table_words[_ODD_DENOM, _ODD_SIZE]()
comptime _EXP_BITS = _table_words[_RECIPROCAL_FACTORIAL_BITS, 600, 4]()


def _reciprocal_factorial_bits(n: Int) -> Int:
    """An upper bound of log2(1/n!), for n < 600."""
    var v = Int(global_constant[_EXP_BITS]()[n])
    return v - 65536 if v >= 32768 else v


def _exp_taylor_bound(mag: Int, prec: Int) -> Int:
    """The terms of the exponential series for `|x| <= 2**mag`, `mag <= -2`,
    that leave a truncation error below `2**(-prec - 1)`."""
    var i = 1
    while mag * i + _reciprocal_factorial_bits(i) >= -prec - 1:
        i += 1
    return i


# ---------------------------------------------------------------- limbs


@always_inline
def _copy(target: MutSpan[UInt64, _], source: ImmSpan[UInt64, _], n: Int):
    var dest = _limb_slice(target, 0, n)
    var src = _limb_slice(source, 0, n)
    for i in range(n):
        dest[i] = src[i]


@always_inline
def _zero(target: MutSpan[UInt64, _], n: Int):
    _limb_slice(target, 0, n).fill(0)


def _leading_zeros(w: ImmSpan[UInt64, _], n: Int) -> Int:
    var zeros = 0
    for i in range(n - 1, -1, -1):
        var limb = w[i]
        if limb:
            return zeros + Int(count_leading_zeros(limb))
        zeros += 64
    return zeros


def _bits_at(words: Span[UInt32, _], position: Int) -> UInt64:
    """Bits [position, position + 64) of a magnitude's words, zero outside."""
    var q = position >> 5
    var o = UInt128(position & 31)
    var window = UInt128(0)
    for j in range(3):
        var i = q + j
        if i >= 0 and i < len(words):
            window |= UInt128(words[i]) << UInt128(32 * j)
    return UInt64(window >> o)


def _fixed_from_float(x: Float, target: MutSpan[UInt64, _], n: Int, shift: Int) -> Bool:
    """target[0, n) = floor(|x| 2**shift), which must fit n limbs; whether
    bits were dropped."""
    var small = x._significand._inline_words()
    var words = x._significand._words_span(small)
    # Bit 0 of the significand lands at bit k of the result.
    var k = x._exponent - x.precision() + shift
    var dest = _limb_slice(target, 0, n)
    for i in range(n):
        dest[i] = _bits_at(words, 64 * i - k)
    if k >= 0:
        return False
    for i in range(min(len(words), ((-k) + 31) // 32)):
        var below = (-k) - 32 * i
        var word = words[i]
        if below < 32:
            word &= (UInt32(1) << UInt32(below)) - 1
        if word:
            return True
    return False


@always_inline
def _limbs_integer(t: ImmSpan[UInt64, _], n: Int, negative: Bool) raises -> Integer:
    var source = _limb_slice(t, 0, n)
    if n == 1:
        return Integer._from_wide_magnitude(source[0], negative)
    var used = _used(source)
    if not used:
        return Integer(0)
    return _division_result(_limb_slice(source, 0, used), 0, negative)


def _fixed_ball(
    t: ImmSpan[UInt64, _], tn: Int, wn: Int, negative: Bool,
    exponent: Int, error: UInt64, extra: _Radius, prec: Int,
) raises -> Ball:
    """The ball of `t[0, tn) 2**(exponent - 64 wn)`, signed, with `error`
    units of `2**(exponent - 64 wn)` and `extra` more. The midpoint is rounded
    once to nearest at `prec` bits straight from the limbs: its top `prec`
    bits, then the half bit and the sticky bits below; the rounding is added
    to the radius."""
    var radius = _up(UInt128(error), exponent - 64 * wn).add(extra)
    # The caller supplies tn initialized limbs. Trim only this prefix.
    var source = _limb_slice(t, 0, tn)
    var n = tn
    while n and source[n - 1] == 0:
        n -= 1
    if not n:
        var zero = _RoundedBinary(0, negative, Integer(0), 0, FloatFormat(prec), NumericStatus())
        return _from_record(zero^, radius, prec)
    var bits = 64 * n - Int(count_leading_zeros(source[n - 1]))
    var limbs = (prec + 63) // 64
    var buffer = Array[UInt64, _LONG_LIMBS + 2](uninitialized=True)
    var top = Span(buffer)
    var discard = bits - prec
    var inexact = False
    var up = False
    if discard > 0:
        _shift_right_limbs(source, discard, _limb_slice(top, 0, limbs))
        var at = discard - 1
        var half = (source[at >> 6] >> UInt64(at & 63)) & 1
        var sticky = (source[at >> 6] & ((UInt64(1) << UInt64(at & 63)) - 1)) != 0
        for i in range(at >> 6):
            if sticky:
                break
            sticky = source[i] != 0
        inexact = half == 1 or sticky
        up = half == 1 and (sticky or (top[0] & 1) == 1)
        if up:
            var carry = UInt64(1)
            for i in range(limbs):
                var v = top[i] + carry
                carry = UInt64(Int(v < carry))
                top[i] = v
            # A carry into bit prec: 2**prec, which is 2**(prec - 1) at the next exponent.
            var overflow: Bool
            if prec & 63 == 0:
                overflow = carry == 1
            else:
                overflow = ((top[limbs - 1] >> UInt64(prec & 63)) & 1) == 1
            if overflow:
                # All lower limbs wrapped to zero. Set the only remaining
                # significand bit directly, including at a limb boundary.
                top[limbs - 1] = UInt64(1) << UInt64((prec - 1) & 63)
                bits += 1
    else:
        for i in range(n):
            top[i] = source[i]
        # The shifted value occupies exactly limbs words. Its zero carry
        # can use the extra slot when the two bit counts round up.
        _ = _shift_left_limbs(top, n, -discard)
    var significand = _limbs_integer(top, limbs, False)
    var e = bits + exponent - 64 * wn
    if inexact:
        radius = radius.add(_Radius.power_of_two(e - prec - 1))
    if radius.infinite:
        return Ball.unbounded(prec)
    var status = NumericStatus._make(Int(inexact), _rounded_direction(negative, up) if inexact else 0)
    var record = _RoundedBinary(1, negative, significand^, e, FloatFormat(prec), status)
    return Ball(_midpoint=Float(_rounded=record^), _radius=radius, _kind=_FINITE)


def _square_root_limbs(source: ImmSpan[UInt64, _], sn: Int, target: MutSpan[UInt64, _], tn: Int) raises:
    """target[0, tn) = floor(sqrt(source[0, sn)))."""
    var root = isqrt(_limbs_integer(source, sn, False))
    var small = root._inline_words()
    _load_limbs(root._words_span(small), 0, _limb_slice(target, 0, tn))


# ---------------------------------------------------------------- series


@always_inline
def _row[mutable: Bool, //, origin: Origin[mut=mutable]](
    rows: Span[UInt64, origin], i: Int, xn: Int,
) -> Span[UInt64, origin]:
    """Row i of a table of powers: y**i, at i xn."""
    return _limb_slice(rows, i * xn, (i + 1) * xn)


def _powers(rows: MutSpan[UInt64, _], xn: Int, m: Int, scratch: MutSpan[UInt64, _]) raises:
    """Rows 2 to m (m even) of the powers of the fraction y in row 1, each a
    truncated product: y**k = (y**(k/2))**2 and y**(k-1) = y**(k/2)
    y**(k/2 - 1), with each power at most one unit and a fraction low for
    y < 1. scratch holds 2 xn limbs."""
    _ = _multiply_full(_row(rows, 1, xn), xn, _row(rows, 1, xn), xn, scratch, square=True)
    _copy(_row(rows, 2, xn), _limb_slice(scratch, xn, len(scratch)), xn)
    var k = 4
    while k <= m:
        _ = _multiply_full(_row(rows, k // 2, xn), xn, _row(rows, k // 2 - 1, xn), xn, scratch)
        _copy(_row(rows, k - 1, xn), _limb_slice(scratch, xn, len(scratch)), xn)
        _ = _multiply_full(_row(rows, k // 2, xn), xn, _row(rows, k // 2, xn), xn, scratch, square=True)
        _copy(_row(rows, k, xn), _limb_slice(scratch, xn, len(scratch)), xn)
        k += 2


def _series_sum(
    s: MutSpan[UInt64, _], rows: ImmSpan[UInt64, _], xn: Int, m: Int, terms: Int,
    numer: ImmSpan[UInt64, _], denom: ImmSpan[UInt64, _], first: Int, stride: Int,
    independent: Bool, alternating: Bool, t: MutSpan[UInt64, _],
) raises:
    """The sum of c_j y**j for j < terms by rectangular splitting (Paterson and
    Stockmeyer, 1973; Smith, 1989; with integer coefficients over shared
    denominators, Johansson, Efficient implementation of elementary functions
    in the medium-precision range, ARITH 22, 2015), signs alternating from +
    when asked, left in s scaled by the first group's denominator.

    Coefficient j is numer[i] / denom[i] for i = first + stride j, within a
    group of terms that share the denominator. Blocks of m terms take one word
    multiply-add each against the rows of powers, from the highest block
    down, and each block's sum is multiplied by y**m (row m) before the next.
    At a group boundary the sum moves to the lower group's denominator: for
    nested groups (factorials) by one word division, for independent ones
    (odd reciprocals) by multiplying by the new denominator and dividing by
    the old. A negative partial sum, which only alternating signs give, is
    lifted by the old denominator before the division and lowered after.

    s holds xn + 1 limbs, the top one the integer part (one more limb for
    independent groups); t holds 2 xn + 2."""
    var acc = _limb_slice(s, 0, xn + 1 + Int(independent))
    acc.fill(0)
    var power = (terms - 1) % m
    var j = terms - 1
    # Denominators are positive. Zero marks the start of the first group.
    var old_denom = UInt64(0)
    while j >= 0:
        var index = first + stride * j
        var c = numer[index]
        var new_denom = denom[index]
        var negative = alternating and j % 2 == 1
        if old_denom != 0 and new_denom != old_denom:
            var lift = alternating and not negative
            if lift:
                s[xn] += old_denom
            if independent:
                acc[xn + 1] = _multiply_by_limb(_limb_slice(acc, 0, xn + 1), new_denom)
                _ = _divide_limbs_by_limb(acc, old_denom)
                if s[xn + 1] != 0:
                    raise Error("apn_mojo internal error: a series sum lost a carry; please report it.")
                if lift:
                    s[xn] -= new_denom
            else:
                _ = _divide_limbs_by_limb(acc, old_denom)
                if lift:
                    s[xn] -= 1
        if power == 0:
            # m is even, so the constant term of every block is positive.
            # A one-term leading block contributes c * y**m directly.
            if j == 0:
                s[xn] += c
            elif j == terms - 1:
                s[xn] = _multiply_limb_into(acc, _row(rows, m, xn), c)
            else:
                s[xn] += c
                _ = _multiply_full(s, xn + 1, _row(rows, m, xn), xn, t)
                _copy(s, _limb_slice(t, xn, len(t)), xn + 1)
            power = m - 1
        else:
            var row = _row(rows, power, xn)
            if negative:
                acc[xn] -= _subtract_mul_limbs(acc, row, c)
            else:
                acc[xn] += _multiply_limb_into[add=True](acc, row, c)
            power -= 1
        old_denom = new_denom
        j -= 1


@always_inline
def _block_size(terms: Int) -> Int:
    """The even m near sqrt(terms): rows of powers against blocks of products."""
    var m = 2
    while m * m < terms:
        m += 2
    return m


struct _SeriesBuffers:
    """The sum has an integer limb and a carry slot. Products take two rows."""

    var sum: Array[UInt64, _LONG_LIMBS + 2]
    var product: Array[UInt64, 2 * _LONG_LIMBS + 2]

    @always_inline
    def __init__(out self):
        self.sum = Array[UInt64, _LONG_LIMBS + 2](uninitialized=True)
        self.product = Array[UInt64, 2 * _LONG_LIMBS + 2](uninitialized=True)


def _exp_series(y: MutSpan[UInt64, _], x: ImmSpan[UInt64, _], xn: Int, terms: Int, work: MutSpan[UInt64, _]) raises -> UInt64:
    """y[0, xn + 1) = the sum of x**k / k! for k < terms, x a fraction of xn
    limbs; returns the error in units of the last limb, at most 2. The
    coefficients' scaled errors (each power's below a unit and a fraction,
    weighted by 1/k!, which sum below e - 2 past the exact first two terms)
    stay below a unit through the divisions, and the final division adds one.
    work holds (m + 1) xn limbs, m ~ sqrt(terms)."""
    if terms <= 3:
        if terms <= 1:
            _zero(y, xn)
            y[xn] = UInt64(terms)
            return 0
        if terms == 2:
            _copy(y, x, xn)
            y[xn] = 1
            return 0
        # 1 + x + x**2 / 2
        # The square occupies the first 2 * xn limbs of series scratch.
        var square = _limb_slice(work, 0, 2 * xn)
        _ = _multiply_full(x, xn, x, xn, square, square=True)
        var upper = _limb_slice(square, xn, len(square))
        _shift_right_limbs(upper, 1)
        _copy(y, x, xn)
        y[xn] = _add_limbs(y, upper, xn) + 1
        return 2
    var m = _block_size(terms)
    var rows = _limb_slice(work, 0, (m + 1) * xn)
    var series = _SeriesBuffers()
    var s = Span(series.sum)
    var t = Span(series.product)
    _copy(_row(rows, 1, xn), x, xn)
    _powers(rows, xn, m, t)
    var numer = Span(global_constant[_FACT_NUM]())
    var denom = Span(global_constant[_FACT_DEN]())
    _series_sum(s, rows, xn, m, terms, numer, denom, 0, 1, False, False, t)
    _ = _divide_limbs_by_limb(_limb_slice(s, 0, xn + 1), denom[0])
    _copy(y, s, xn + 1)
    return 2


def _sin_cos_series(ysin: MutSpan[UInt64, _], ycos: MutSpan[UInt64, _], x: ImmSpan[UInt64, _], xn: Int, terms: Int, sin_only: Bool, alternating: Bool, work: MutSpan[UInt64, _]) raises -> UInt64:
    """`ysin[0, xn)` = the sum of (-1)**k x**(2k+1) / (2k+1)! and `ycos[0, xn)`
    = the sum of (-1)**k x**(2k) / (2k)! for k < terms (without the signs,
    sinh and cosh), x a fraction of xn limbs; returns the error in units, at
    most 2, as for the exponential's series. Both sums share the powers of
    x**2. A cosine of 1, which the limbs cannot hold, is 1 - ulp."""
    if terms <= 1:
        if terms == 0:
            _zero(ysin, xn)
            if not sin_only:
                _zero(ycos, xn)
            return 0
        _copy(ysin, x, xn)
        if not sin_only:
            for i in range(xn):
                ycos[i] = UInt64.max
        return 1
    var m = _block_size(terms)
    var rows = _limb_slice(work, 0, (m + 1) * xn)
    var series = _SeriesBuffers()
    var s = Span(series.sum)
    var t = Span(series.product)
    _ = _multiply_full(x, xn, x, xn, t, square=True)
    _copy(_row(rows, 1, xn), _limb_slice(t, xn, len(t)), xn)
    if terms > 2:
        _powers(rows, xn, m, t)
    var numer = Span(global_constant[_FACT_NUM]())
    var denom = Span(global_constant[_FACT_DEN]())
    var denominator = denom[0]
    if not sin_only:
        _series_sum(s, rows, xn, m, terms, numer, denom, 0, 2, False, alternating, t)
        _ = _divide_limbs_by_limb(_limb_slice(s, 0, xn + 1), denominator)
        if s[xn] == 0:
            _copy(ycos, s, xn)
        else:
            for i in range(xn):
                ycos[i] = UInt64.max
    _series_sum(s, rows, xn, m, terms, numer, denom, 1, 2, False, alternating, t)
    _ = _divide_limbs_by_limb(_limb_slice(s, 0, xn + 1), denominator)
    _ = _multiply_full(s, xn + 1, x, xn, t)
    _copy(ysin, _limb_slice(t, xn, len(t)), xn)
    return 2


def _atan_series(y: MutSpan[UInt64, _], x: ImmSpan[UInt64, _], xn: Int, terms: Int, alternating: Bool, work: MutSpan[UInt64, _]) raises -> UInt64:
    """y[0, xn) = the sum of (-1)**k x**(2k+1) / (2k+1) for k < terms
    (without the signs, atanh's), x a fraction of xn limbs; returns the error
    in units: at most 2, and 3 for the two-term closed form, whose division
    by 3 adds one."""
    if terms <= 2:
        if terms == 0:
            _zero(y, xn)
            return 0
        if terms == 1:
            _copy(y, x, xn)
            return 0
        # x (1 -+ x**2 / 3)
        var square = Array[UInt64, 2 * _LONG_LIMBS](uninitialized=True)
        var cube = work
        _ = _multiply_full(x, xn, x, xn, Span(square), square=True)
        _ = _multiply_full(_limb_slice(Span(square), xn, 2 * xn), xn, x, xn, cube)
        _ = _divide_limbs_by_limb(_limb_slice(cube, xn, 2 * xn), 3)
        _copy(y, x, xn)
        if alternating:
            _ = _subtract_limbs(y, _limb_slice(cube, xn, len(cube)), xn)
        else:
            _ = _add_limbs(y, _limb_slice(cube, xn, len(cube)), xn)
        return 3
    var m = _block_size(terms)
    var rows = _limb_slice(work, 0, (m + 1) * xn)
    var series = _SeriesBuffers()
    var s = Span(series.sum)
    var t = Span(series.product)
    _ = _multiply_full(x, xn, x, xn, t, square=True)
    _copy(_row(rows, 1, xn), _limb_slice(t, xn, len(t)), xn)
    _powers(rows, xn, m, t)
    var numer = Span(global_constant[_ODD_NUM]())
    var denom = Span(global_constant[_ODD_DEN]())
    _series_sum(s, rows, xn, m, terms, numer, denom, 0, 1, True, alternating, t)
    _ = _divide_limbs_by_limb(_limb_slice(s, 0, xn + 1), denom[0])
    _ = _multiply_full(s, xn + 1, x, xn, t)
    _copy(y, _limb_slice(t, xn, len(t)), xn)
    return 2


# ---------------------------------------------------------------- reductions


@fieldwise_init
struct _Reduced(ImplicitlyCopyable):
    var ok: Bool
    var quotient: Int
    var error: UInt64


def _reduce_log2(w: MutSpan[UInt64, _], wn: Int, x: Float, work: MutSpan[UInt64, _]) raises -> _Reduced:
    """`w = |x| - q ln 2` as a fraction of wn limbs in `[0, ln 2)`, with x's
    sign: x = (w + xi error) +- q ln 2 with |xi| <= 1. Within 2 units: one
    from truncating x, and one from ln 2, which is read to tn more limbs
    than w so that a quotient below 2**62 scales its truncation below a unit;
    3 for a negative x, whose ln 2 - r reads ln 2 once more."""
    var exp = x._exponent
    if exp <= -1:
        var error = UInt64(Int(_fixed_from_float(x, w, wn, 64 * wn)))
        if not x._negative:
            return _Reduced(True, 0, error)
        if wn > _LONG_LIMBS:
            return _Reduced(False, 0, 0)
        var d = work
        _read_limbs(_LN2_VALUE, 0, _LONG_LIMBS, wn, d)
        _ = _subtract_limbs[reverse=True](w, d, wn)
        return _Reduced(True, -1, error + 1)
    var tn = ((exp + 2) + 63) // 64
    var dn = wn + tn
    var nn = wn + 2 * tn
    if dn > _LONG_LIMBS or tn > 1:
        return _Reduced(False, 0, 0)
    var packed = _limb_slice(work, 0, 2 * (nn + 1))
    var u = _limb_slice(packed, 0, nn + 1)
    var d = _limb_slice(packed, nn + 1, nn + 1 + dn)
    var q = _limb_slice(packed, nn + 1 + dn, len(packed))
    _read_limbs(_LN2_VALUE, 0, _LONG_LIMBS, dn, d)
    _ = _fixed_from_float(x, u, nn, 64 * dn)
    u[nn] = 0
    _divide_ranges[packed=True](packed, dn)
    # The quotient has nn + 1 - dn = tn + 1 limbs; |x| < 2**63 keeps it in one.
    var quotient = q[0]
    if q[1] != 0 or quotient >> 62:
        return _Reduced(False, 0, 0)
    if not x._negative:
        _copy(w, _limb_slice(u, tn, len(u)), wn)
        return _Reduced(True, Int(quotient), 2)
    # x < 0: w = ln 2 - r, q = -(q + 1).
    _copy(w, _limb_slice(d, tn, len(d)), wn)
    _ = _subtract_limbs(w, _limb_slice(u, tn, len(u)), wn)
    return _Reduced(True, -Int(quotient) - 1, 3)


def _reduce_pi4(w: MutSpan[UInt64, _], wn: Int, x: Float, work: MutSpan[UInt64, _]) raises -> _Reduced:
    """`|x|` reduced modulo pi/4 into `[0, pi/4)` as a fraction of wn limbs,
    with the octant `floor(|x| / (pi/4)) mod 8` as the quotient; an odd octant
    stores `pi/4 - r`. Within 2 units, as `_reduce_log2` with pi/4 for ln 2,
    and 3 for an odd octant, whose pi/4 - r reads pi/4 once more."""
    var exp = x._exponent
    if exp <= -1:
        var error = UInt64(Int(_fixed_from_float(x, w, wn, 64 * wn)))
        return _Reduced(True, 0, error)
    if exp == 0:
        if wn > _LONG_LIMBS:
            return _Reduced(False, 0, 0)
        var error = UInt64(Int(_fixed_from_float(x, w, wn, 64 * wn)))
        var d = work
        _read_limbs(_QUARTER_PI_VALUE, 0, _LONG_LIMBS, wn, d)
        if _compare(w, d, wn) < 0:
            return _Reduced(True, 0, error)
        # pi/4 <= |x| < 1: octant 1, w = pi/4 - (|x| - pi/4).
        _ = _subtract_limbs(w, d, wn)
        _ = _subtract_limbs[reverse=True](w, d, wn)
        return _Reduced(True, 1, error + 2)
    var tn = ((exp + 2) + 63) // 64
    var dn = wn + tn
    var nn = wn + 2 * tn
    if dn > _LONG_LIMBS or tn > 1:
        return _Reduced(False, 0, 0)
    var packed = _limb_slice(work, 0, 2 * (nn + 1))
    var u = _limb_slice(packed, 0, nn + 1)
    var d = _limb_slice(packed, nn + 1, nn + 1 + dn)
    var q = _limb_slice(packed, nn + 1 + dn, len(packed))
    _read_limbs(_QUARTER_PI_VALUE, 0, _LONG_LIMBS, dn, d)
    _ = _fixed_from_float(x, u, nn, 64 * dn)
    u[nn] = 0
    _divide_ranges[packed=True](packed, dn)
    var octant = Int(q[0] % 8)
    if octant % 2 == 0:
        _copy(w, _limb_slice(u, tn, len(u)), wn)
        return _Reduced(True, octant, 2)
    _copy(w, _limb_slice(d, tn, len(d)), wn)
    _ = _subtract_limbs(w, _limb_slice(u, tn, len(u)), wn)
    return _Reduced(True, octant, 3)


# ---------------------------------------------------------------- table steps


@always_inline
def _split_top(w: MutSpan[UInt64, _], wn: Int, wp: Int) -> Tuple[UInt64, UInt64]:
    """Take the table indices off the top of the fraction w: its top 8 bits
    up to 512 bits of working precision, else its top 5 bits and the next 5
    (tables of 2**8, or two of 2**5, entries). w keeps the rest, below
    2**-8 or 2**-10."""
    var top = w[wn - 1]
    if wp <= _SHORT_PREC:
        var p1 = top >> 56
        w[wn - 1] = top - (p1 << 56)
        return (p1, UInt64(0))
    var p1 = top >> 59
    var p2 = (top - (p1 << 59)) >> 54
    w[wn - 1] = top - (p1 << 59) - (p2 << 54)
    return (p1, p2)


def _rotate(
    sin_a: ImmSpan[UInt64, _], cos_a: ImmSpan[UInt64, _],
    sin_b: ImmSpan[UInt64, _], cos_b: ImmSpan[UInt64, _],
    sin_out: MutSpan[UInt64, _], cos_out: MutSpan[UInt64, _], ta: MutSpan[UInt64, _], tb: MutSpan[UInt64, _], wn: Int,
) raises:
    """sin(a + b) = sin a cos b + cos a sin b and cos(a + b) = cos a cos b -
    sin a sin b, as fractions of wn limbs. With e_a and e_b units of error in
    the inputs, the results are within 2 e_a + 2 e_b + 3 units: each product
    is off by the sum of its factors' errors (both factors are below 1), by
    their product (below a unit) and by its truncation (one unit). ta and tb
    hold 2 wn limbs each; the outputs may not alias the inputs."""
    if wn == 1:
        # Keep the four high halves in registers. Truncate each product
        # before combining them, exactly as for longer fractions.
        var sa = UInt128(sin_a[0])
        var ca = UInt128(cos_a[0])
        var sb = UInt128(sin_b[0])
        var cb = UInt128(cos_b[0])
        sin_out[0] = UInt64(sa * cb >> 64) + UInt64(ca * sb >> 64)
        cos_out[0] = UInt64(ca * cb >> 64) - UInt64(sa * sb >> 64)
        return
    _ = _multiply_full(sin_a, wn, cos_b, wn, ta)
    _ = _multiply_full(cos_a, wn, sin_b, wn, tb)
    _copy(sin_out, _limb_slice(ta, wn, len(ta)), wn)
    _ = _add_limbs(sin_out, _limb_slice(tb, wn, len(tb)), wn)
    _ = _multiply_full(cos_a, wn, cos_b, wn, ta)
    _ = _multiply_full(sin_a, wn, sin_b, wn, tb)
    _copy(cos_out, _limb_slice(ta, wn, len(ta)), wn)
    _ = _subtract_limbs(cos_out, _limb_slice(tb, wn, len(tb)), wn)


# ---------------------------------------------------------------- exp


def _exp_medium(x: Float, prec: Int, minus_one: Bool) raises -> Optional[Ball]:
    """exp(x), or expm1(x) with minus_one, of a finite nonzero Float, at
    `prec` bits below 4608 bits; None outside."""
    var exp = x._exponent
    # Tiny and huge arguments go to the general kernel.
    if exp < (-prec - 4 if minus_one else -(prec // 2) - 4) or exp > 60:
        return None
    var wp = prec + 8
    if minus_one and exp <= 0:
        wp += -exp
    var wn = (wp + 63) // 64
    var wprounded = 64 * wn
    wp = max(wp, wprounded - 60)
    if wp > _LONG_PREC:
        return None
    var scratch = Array[UInt64, _SCRATCH](uninitialized=True)
    return _exp_fixed(x, prec, minus_one, wp, wn, Span(scratch))


def _exp_fixed(
    x: Float, prec: Int, minus_one: Bool, wp: Int, wn: Int, work: MutSpan[UInt64, _],
) raises -> Optional[Ball]:
    var wprounded = 64 * wn
    var reduced_store = Array[UInt64, _LONG_LIMBS + 1](uninitialized=True)
    var sum_store = Array[UInt64, _LONG_LIMBS + 1](uninitialized=True)
    var product = Array[UInt64, 2 * _LONG_LIMBS + 1](uninitialized=True)
    var w = _limb_slice(Span(reduced_store), 0, wn + 1)
    var t = _limb_slice(Span(sum_store), 0, wn + 1)
    var u = _limb_slice(Span(product), 0, 2 * wn + 1)
    var reduced = _reduce_log2(w, wn, x, work)
    if not reduced.ok:
        return None
    var n = reduced.quotient
    # err(w) propagates through exp' < 3.
    var error = reduced.error * 3
    var p1, p2 = _split_top(w, wn, wp)
    var r = _leading_zeros(w, wn)
    var big_n = _exp_taylor_bound(-r, wp)
    if big_n < 60:
        error += _exp_series(t, w, wn, big_n, work)
        error += UInt64(1) << UInt64(wprounded - wp)
    else:
        # cosh from sinh by a square root.
        big_n = (big_n + 1) // 2
        error += _sin_cos_series(t, u, w, wn, big_n, True, False, work)
        error += UInt64(1) << UInt64(wprounded - wp)
        _ = _multiply_full(t, wn, t, wn, u, square=True)
        u[2 * wn] = 1
        _square_root_limbs(u, 2 * wn + 1, w, wn + 1)
        t[wn] = w[wn] + _add_limbs(t, w, wn)
        # cosh's error is below sinh's, plus 1 from the square root.
        error = 2 * error + 1
    var final: ImmSpan[UInt64, ImmOrigin(origin_of(sum_store, product))] = t.as_imm()
    var final_n = wn + 1
    if wp <= _SHORT_PREC:
        if p1 != 0:
            # t / 2 < 1 times exp(p1/256) / 2: (t + e1)(u + 1) + 1 within e1 + 4.
            _shift_right_limbs(t, 1)
            error = (error >> 1) + 2
            _read_limbs(_EXP_SHORT, Int(p1), _SHORT_LIMBS, wn, work)
            _ = _multiply_full(t, wn, work, wn, u)
            error += 4
            final = _limb_slice(u, wn, 2 * wn).as_imm()
            final_n = wn
            n += 2
    elif p1 != 0 or p2 != 0:
        _shift_right_limbs(t, 1)
        error = (error >> 1) + 2
        var a = work
        var b = _limb_slice(work, wn, 2 * wn)
        _read_limbs(_EXP_LONG_COARSE, Int(p1), _LONG_LIMBS, wn, a)
        _read_limbs(_EXP_LONG_FINE, Int(p2), _LONG_LIMBS, wn, b)
        _ = _multiply_full(a, wn, b, wn, u)
        # The table product is within 4 units; times t, within e1 + 6.
        _copy(w, _limb_slice(u, wn, len(u)), wn)
        _ = _multiply_full(t, wn, w, wn, u)
        error += 6
        final = _limb_slice(u, wn, 2 * wn).as_imm()
        final_n = wn
        n += 3
    if not minus_one:
        return _fixed_ball(final, final_n, wn, False, n, error, _Radius.zero(), prec)
    # expm1: final 2**(n - 64 wn) - 1, rounded once on the limbs rather than
    # subtracting the one from a rounded ball.
    var shift = 64 * wn - n
    var difference = work
    if shift < 0:
        # exp(x) is far above 1 and the one lies below the last limb. The exact
        # value 2**g - 1, g = -shift, lies strictly inside ((value - 1) 2**g,
        # value 2**g), which holds no point or midpoint of the grid at prec
        # bits since the value has more than prec + 8 bits; so does
        # value 2**64 - 1, one limb lower, which rounds the same way in every
        # mode.
        difference[0] = UInt64.max
        _copy(_limb_slice(difference, 1, len(difference)), final, final_n)
        _ = _subtract_one(_limb_slice(difference, 1, final_n + 1), 1)
        return _fixed_ball(difference, final_n + 1, wn + 1, False, n, 0, _up(UInt128(error), n - 64 * wn), prec)
    if shift >= 64 * final_n + prec + 2:
        # exp(x) < 2**-(prec + 2): expm1 is -(1 - v) with v below a quarter
        # unit of 1, in the same rounding cell as -(1 - 2**-(64 L)) for
        # 64 L >= prec + 3.
        var limbs = (prec + 66) // 64
        for i in range(limbs):
            difference[i] = UInt64.max
        return _fixed_ball(difference, limbs, limbs, True, 0, 0, _up(UInt128(error), n - 64 * wn), prec)
    if shift < 64 * final_n:
        var limb = shift >> 6
        var bit = UInt64(1) << UInt64(shift & 63)
        var above = final[limb] >= bit
        for i in range(limb + 1, final_n):
            above = above or final[i] != 0
        if above:
            _copy(difference, final, final_n)
            _ = _subtract_one(_limb_slice(difference, limb, final_n), bit)
        else:
            _zero(difference, final_n)
            difference[limb] = bit
            _ = _subtract_limbs(difference, final, final_n)
        return _fixed_ball(difference, final_n, wn, not above, n, error, _Radius.zero(), prec)
    # 2**shift - final with the bit up to prec + 2 limbs above: a few limbs more.
    var value = _limbs_integer(final, final_n, False)
    var record = _round_ratio(value - (Integer(1) << shift), Integer(1), ArithmeticContext(format=FloatFormat(prec)), scale=Int128(-shift))
    return _from_record(record, _up(UInt128(error), n - 64 * wn), prec)


# ---------------------------------------------------------------- sin and cos


struct _TrigBuffers:
    """Separate fields let the rotation borrow both inputs and both outputs."""

    var sin_a: Array[UInt64, _LONG_LIMBS]
    var cos_a: Array[UInt64, _LONG_LIMBS]
    var sin_b: Array[UInt64, _LONG_LIMBS]
    var cos_b: Array[UInt64, _LONG_LIMBS]

    @always_inline
    def __init__(out self):
        self.sin_a = Array[UInt64, _LONG_LIMBS](uninitialized=True)
        self.cos_a = Array[UInt64, _LONG_LIMBS](uninitialized=True)
        self.sin_b = Array[UInt64, _LONG_LIMBS](uninitialized=True)
        self.cos_b = Array[UInt64, _LONG_LIMBS](uninitialized=True)


@fieldwise_init
struct _SinCos[o: ImmOrigin](ImplicitlyCopyable):
    """Fixed-point fractions borrowed from the caller's rotation buffers."""

    var sine: ImmSpan[UInt64, Self.o]
    var cosine: ImmSpan[UInt64, Self.o]
    var sin_negative: Bool
    var cos_negative: Bool
    var error: UInt64


def _sin_cos_size(x: Float, prec: Int) -> Tuple[Int, Int]:
    """The working precision and limbs for sin and cos of x at `prec` bits;
    no limbs where the kernel does not apply."""
    var exp = x._exponent
    if exp < -(prec // 2) - 2 or exp > 60:
        return (0, 0)
    var wp = prec + 8
    if exp <= 0:
        wp += -exp
    var wn = (wp + 63) // 64
    wp = max(wp, 64 * wn - 60)
    if wp > _LONG_PREC:
        return (0, 0)
    return (wp, wn)


def _sin_cos_medium(x: Float, radius: _Radius, prec: Int) raises -> Optional[Tuple[Ball, Ball]]:
    """`(sin x, cos x)` at `prec` bits for a finite nonzero Float x, or of the
    ball of x with radius `radius`, below 4608 bits; None outside, and None
    when x lies so near a zero of either that the result would lose relative
    accuracy (the general kernel then takes more bits of pi)."""
    var size = _sin_cos_size(x, prec)
    if not size[1]:
        return None
    var buffers = _TrigBuffers()
    var f = _sin_cos_fixed(x, size[0], size[1], buffers)
    if not f:
        return None
    return (
        _sin_cos_ball(f.value(), False, radius, prec),
        _sin_cos_ball(f.value(), True, radius, prec),
    )


def _sin_or_cos_medium(x: Float, radius: _Radius, prec: Int, cosine: Bool) raises -> Optional[Ball]:
    """sin x, or cos x with `cosine`, as `_sin_cos_medium`, rounding only the
    one asked for."""
    var size = _sin_cos_size(x, prec)
    if not size[1]:
        return None
    var buffers = _TrigBuffers()
    var f = _sin_cos_fixed(x, size[0], size[1], buffers)
    if not f:
        return None
    return _sin_cos_ball(f.value(), cosine, radius, prec)


def _sin_cos_ball(f: _SinCos[_], cosine: Bool, radius: _Radius, prec: Int) raises -> Ball:
    """sin x, or cos x with `cosine`, from the kernel's limbs, for an argument
    within `radius` r of x. By Taylor's theorem the value moves by at most
    `A r + r**2 / 2`, A above the other function's absolute value (the
    derivative's, and the second derivative is at most 1), here from that
    value's top limb and the error; and by at most r, the derivative being at
    most 1. The smaller bound joins the radius."""
    var wn = len(f.sine)
    var value = f.cosine if cosine else f.sine
    var other = f.sine if cosine else f.cosine
    var extra = _Radius.zero()
    if not radius.is_zero():
        var bound = _up(UInt128(other[wn - 1]) + 1, -64).add(_up(UInt128(f.error), -64 * wn))
        extra = bound.multiply(radius).add(radius.multiply(radius).scale2(-1))
        if extra.compare(radius) > 0:
            extra = radius
    return _fixed_ball(value, wn, wn, f.cos_negative if cosine else f.sin_negative, 0, f.error, extra, prec)


def _sin_cos_fixed(x: Float, wp: Int, wn: Int, mut out_buf: _TrigBuffers) raises -> Optional[
    _SinCos[ImmOrigin(origin_of(out_buf.sin_a, out_buf.cos_a, out_buf.sin_b, out_buf.cos_b))]
]:
    var wprounded = 64 * wn
    var reduced_store = Array[UInt64, _LONG_LIMBS](uninitialized=True)
    var product_a = Array[UInt64, 2 * _LONG_LIMBS](uninitialized=True)
    var product_b = Array[UInt64, 2 * _LONG_LIMBS](uninitialized=True)
    var scratch = Array[UInt64, _SCRATCH](uninitialized=True)
    var work = Span(scratch)
    var w = _limb_slice(Span(reduced_store), 0, wn)
    var sina = _limb_slice(Span(out_buf.sin_a), 0, wn)
    var cosa = _limb_slice(Span(out_buf.cos_a), 0, wn)
    var sinb = _limb_slice(Span(out_buf.sin_b), 0, wn)
    var cosb = _limb_slice(Span(out_buf.cos_b), 0, wn)
    var ta = Span(product_a)
    var tb = Span(product_b)
    var reduced = _reduce_pi4(w, wn, x, work)
    if not reduced.ok:
        return None
    var octant = reduced.quotient
    var error = reduced.error
    var sin_negative = (octant >= 4) != x._negative
    var cos_negative = octant >= 2 and octant <= 5
    var swap = octant == 1 or octant == 2 or octant == 5 or octant == 6
    var p1, p2 = _split_top(w, wn, wp)
    var r = _leading_zeros(w, wn)
    var big_n = (_exp_taylor_bound(-r, wp) + 1) // 2
    if big_n < 14:
        error += _sin_cos_series(sina, cosa, w, wn, big_n, False, True, work)
        error += UInt64(1) << UInt64(wprounded - wp)
    else:
        # cos from sin by a square root, 1 more unit.
        error += _sin_cos_series(sina, cosa, w, wn, big_n, True, True, work)
        error += UInt64(1) << UInt64(wprounded - wp)
        var nonzero = False
        for i in range(wn):
            nonzero = nonzero or sina[i] != 0
        if not nonzero:
            for i in range(wn):
                cosa[i] = UInt64.max
            error = max(error, 1)
        else:
            _ = _multiply_full(sina, wn, sina, wn, ta, square=True)
            # 1 - s**2: the negation of the 2 wn limbs, with a borrow.
            var carry = UInt64(1)
            for i in range(2 * wn):
                var v = ~ta[i] + carry
                carry = UInt64(1) if carry == 1 and v == 0 else UInt64(0)
                ta[i] = v
            _square_root_limbs(ta, 2 * wn, cosa, wn)
            error += 1
    # The table's angle added back (`_rotate`): within 2 e + 2 e_table + 3.
    comptime Output = ImmSpan[UInt64, ImmOrigin(origin_of(out_buf.sin_a, out_buf.cos_a, out_buf.sin_b, out_buf.cos_b))]
    var sin_out: Output
    var cos_out: Output
    if p1 != 0 or p2 != 0:
        var table_sine = Array[UInt64, _LONG_LIMBS](uninitialized=True)
        var table_cosine = Array[UInt64, _LONG_LIMBS](uninitialized=True)
        var sinc = Span(table_sine)
        var cosc = Span(table_cosine)
        if p1 == 0 or p2 == 0:
            if wp <= _SHORT_PREC:
                _read_limbs(_SIN_COS_SHORT, 2 * Int(p1), _SHORT_LIMBS, wn, sinc)
                _read_limbs(_SIN_COS_SHORT, 2 * Int(p1) + 1, _SHORT_LIMBS, wn, cosc)
            elif p1 != 0:
                _read_limbs(_SIN_COS_LONG_COARSE, 2 * Int(p1), _LONG_LIMBS, wn, sinc)
                _read_limbs(_SIN_COS_LONG_COARSE, 2 * Int(p1) + 1, _LONG_LIMBS, wn, cosc)
            else:
                _read_limbs(_SIN_COS_LONG_FINE, 2 * Int(p2), _LONG_LIMBS, wn, sinc)
                _read_limbs(_SIN_COS_LONG_FINE, 2 * Int(p2) + 1, _LONG_LIMBS, wn, cosc)
            error = 2 * error + 2 + 3
        else:
            var sind = _limb_slice(work, 0, wn)
            var cosd = _limb_slice(work, wn, 2 * wn)
            _read_limbs(_SIN_COS_LONG_COARSE, 2 * Int(p1), _LONG_LIMBS, wn, sinb)
            _read_limbs(_SIN_COS_LONG_COARSE, 2 * Int(p1) + 1, _LONG_LIMBS, wn, cosb)
            _read_limbs(_SIN_COS_LONG_FINE, 2 * Int(p2), _LONG_LIMBS, wn, sind)
            _read_limbs(_SIN_COS_LONG_FINE, 2 * Int(p2) + 1, _LONG_LIMBS, wn, cosd)
            # Two table entries, each within a unit: within 2 + 2 + 3 units.
            _rotate(sinb, cosb, sind, cosd, sinc, cosc, ta, tb, wn)
            error = 2 * error + 2 * (2 + 2 + 3) + 3
        # sin into sinb, cos into cosb (free now).
        _rotate(sina, cosa, sinc, cosc, sinb, cosb, ta, tb, wn)
        sin_out = sinb.as_imm()
        cos_out = cosb.as_imm()
    else:
        sin_out = sina.as_imm()
        cos_out = cosa.as_imm()
    if swap:
        var held = sin_out
        sin_out = cos_out
        cos_out = held
    # Near a zero (only past pi/4, where x itself is not small), the general
    # kernel keeps the relative accuracy that correct rounding needs.
    if x._exponent > 0 and (_leading_zeros(sin_out, wn) > 10 or _leading_zeros(cos_out, wn) > 10):
        return None
    return _SinCos[ImmOrigin(origin_of(out_buf.sin_a, out_buf.cos_a, out_buf.sin_b, out_buf.cos_b))](
        sin_out, cos_out, sin_negative, cos_negative, error,
    )


# ---------------------------------------------------------------- atan


# The argument and divisor each use wn + 1 limbs, the numerator 2 * wn.
# Normalized division needs an equally large workspace after these inputs.
comptime _REDUCTION_ROOM = 2 * (4 * _LONG_LIMBS + 2)


def _atan_medium(x: Float, prec: Int) raises -> Optional[Ball]:
    """atan of a finite nonzero Float at `prec` bits below 4608 bits; None
    outside, and for `|x| = 1`."""
    var exp = x._exponent
    if exp < -(prec // 2) - 2 or exp > prec + 2:
        return None
    var p = x.precision()
    var unit = x._exponent == 1 and x._significand == Integer(1) << (p - 1)
    if unit:
        return None
    var wp = prec - min(0, exp) + 4
    if wp > _LONG_PREC:
        return None
    var wn = (wp + 63) // 64
    var scratch = Array[UInt64, _REDUCTION_ROOM](uninitialized=True)
    return _atan_fixed(x, prec, wp, wn, Span(scratch))


def _atan_fixed(x: Float, prec: Int, wp: Int, wn: Int, block: MutSpan[UInt64, _]) raises -> Ball:
    var result_store = Array[UInt64, _LONG_LIMBS + 2](uninitialized=True)
    var scratch = Array[UInt64, _SCRATCH](uninitialized=True)
    var w = _limb_slice(block, 0, wn + 1)
    var t = _limb_slice(Span(result_store), 0, wn + 2)
    var work = Span(scratch)
    var reciprocal = x._exponent > 0
    var error: UInt64
    if not reciprocal:
        error = UInt64(Int(_fixed_from_float(x, w, wn, 64 * wn)))
    else:
        # w = floor(2**(64 wn) / |x|) < 1.
        var p = x.precision()
        var quotient = (Integer(1) << (64 * wn + p - x._exponent)) // x._significand
        var small = quotient._inline_words()
        _load_limbs(quotient._words_span(small), 0, _limb_slice(w, 0, wn))
        error = 1
    var q1bits = 8 if wp <= _SHORT_PREC else 5
    var p1 = w[wn - 1] >> UInt64(64 - q1bits)
    # atan(w) = atan(p/q) + atan((q w - p)/(q + p w)), within 1 more unit.
    if p1 != 0:
        _reduce_fixed[atan=True](block, wn, p1, q1bits)
        error += 1
    var p2 = UInt64(0)
    if wp > _SHORT_PREC:
        p2 = w[wn - 1] >> 54
        if p2 != 0:
            _reduce_fixed[atan=True](block, wn, p2, 10)
            error += 1
    var r = _leading_zeros(w, wn)
    var big_n = (wp - r + (2 * r - 1)) // (2 * r)
    error += _atan_series(t, w, wn, big_n, True, work)
    var tn = wn
    if p1 != 0:
        if wp <= _SHORT_PREC:
            _read_limbs(_ATAN_SHORT, Int(p1), _SHORT_LIMBS, wn, work)
        else:
            _read_limbs(_ATAN_LONG_COARSE, Int(p1), _LONG_LIMBS, wn, work)
        _ = _add_limbs(t, work, wn)
        error += 1
    if p2 != 0:
        _read_limbs(_ATAN_LONG_FINE, Int(p2), _LONG_LIMBS, wn, work)
        _ = _add_limbs(t, work, wn)
        error += 1
    if reciprocal:
        # pi/2 - atan(1/x) = (pi/2 - 1) - t + 1.
        _read_limbs(_HALF_PI_MINUS_ONE_VALUE, 0, _LONG_LIMBS, wn, work)
        var borrow = _subtract_limbs(work, t, wn)
        _copy(t, work, wn)
        t[wn] = 1 - borrow
        tn += Int(t[wn] != 0)
        error += 1
    # The series' truncation: below 2**(-r (2N + 1)).
    var truncation = _Radius.power_of_two(-r * (2 * big_n + 1))
    return _fixed_ball(t, tn, wn, x._negative, 0, error, truncation, prec)


def _reduce_fixed[atan: Bool](block: MutSpan[UInt64, _], wn: Int, p: UInt64, qbits: Int):
    """Reduce the fraction w for atan or log with Q = 2**qbits.

    Both use the numerator Q w - p. The divisor is Q + p w for atan
    and Q w + p + 2 Q for log. Its integer part is always nonzero.
    """
    debug_assert(0 < qbits <= 14)
    var t_start = wn + 1
    var u_start = 2 * t_start
    var work_start = u_start + 2 * wn
    var denominator = ContiguousSlice(t_start, u_start, None)
    var numerator = ContiguousSlice(u_start, work_start, None)
    var t = block[denominator]
    var u = block[numerator]
    # The integer part of Q*w is exactly p. Store only its fractional
    # limbs above wn zeros, giving (Q*w - p) scaled for the division.
    _zero(u, wn)
    var carry = UInt64(0)
    var shift = UInt64(qbits)
    for i in range(wn):
        var word = block[i]
        var fraction = (word << shift) | carry
        u[wn + i] = fraction
        t[i] = word if atan else fraction
        carry = word >> (64 - shift)
    debug_assert(carry == p)
    var big_q = UInt64(1) << shift
    comptime if atan:
        t[wn] = big_q + _multiply_by_limb(_limb_slice(t, 0, wn), p)
    else:
        t[wn] = 2 * (big_q + p)
    var q, _, _ = _divide_normalized(block, work_start, numerator, denominator)
    debug_assert(len(q) == wn)
    for i in range(wn):
        block[i] = q[i]


# ---------------------------------------------------------------- log


def _log_medium(x: Float, prec: Int) raises -> Optional[Ball]:
    """log of a positive finite Float other than 1 at `prec` bits below 4608
    bits; None outside."""
    var exp = x._exponent
    if exp > 60 or exp < -60:
        return None
    # c >= 0 with |x - 1| <= 2**-c when c > 0.
    var closeness = 0
    if exp == 0 or exp == 1:
        var e = Float(1) - x if exp == 0 else x - Float(1)
        if e.is_zero():
            return None
        closeness = -e._exponent
    if closeness > prec // 2:
        return None
    var wp = prec + closeness + 5
    if wp > _LONG_PREC:
        return None
    var wn = (wp + 63) // 64
    var scratch = Array[UInt64, _REDUCTION_ROOM](uninitialized=True)
    return _log_fixed(x, prec, wp, wn, Span(scratch))


def _log_fixed(x: Float, prec: Int, wp: Int, wn: Int, block: MutSpan[UInt64, _]) raises -> Ball:
    var result_store = Array[UInt64, _LONG_LIMBS + 2](uninitialized=True)
    var scratch = Array[UInt64, _SCRATCH](uninitialized=True)
    var w = _limb_slice(block, 0, wn + 1)
    var t = _limb_slice(Span(result_store), 0, wn + 2)
    var work = Span(scratch)
    var exp = x._exponent
    # w = 2 m - 1 for x = m 2**exp, m in [1/2, 1): the fraction of x 2**(1 - exp).
    var error = UInt64(Int(_fixed_from_float(x, w, wn + 1, 64 * wn + 1 - exp)))
    w[wn] = 0
    var q1bits = 7 if wp <= _SHORT_PREC else 5
    var p1 = w[wn - 1] >> UInt64(64 - q1bits)
    var p2 = UInt64(0)
    var used_series = False
    var big_n = 0
    var r = 0
    var exact_table = True
    for i in range(wn - 1):
        exact_table = exact_table and w[i] == 0
    exact_table = exact_table and w[wn - 1] == p1 << UInt64(64 - q1bits) and error == 0
    if exact_table:
        _zero(t, wn)
    else:
        # log(1 + w) = log(1 + p/q) + log(1 + (q w - p)/(p + q)), 1 more unit.
        w[wn] = _multiply_by_limb(_limb_slice(w, 0, wn), UInt64(1) << UInt64(q1bits)) - p1
        _ = _divide_limbs_by_limb(w, p1 + (UInt64(1) << UInt64(q1bits)))
        error += 1
        # The second reduction, fused with log(1 + v) = 2 atanh(v / (2 + v)):
        # w = (Q w - p2) / (Q w + p2 + 2 Q), Q = 2**q2bits, 3 more units.
        var q2bits = 14 if wp <= _SHORT_PREC else 10
        p2 = w[wn - 1] >> UInt64(64 - q2bits)
        _reduce_fixed[atan=False](block, wn, p2, q2bits)
        error += 3
        r = _leading_zeros(w, wn)
        big_n = max((wp - r + (2 * r - 1)) // (2 * r), 0)
        var series_error = _atan_series(t, w, wn, big_n, False, work)
        _ = _shift_left_limbs(t, wn, 1)
        error += series_error * 2
        used_series = True
    var tn = wn
    t[wn] = 0
    if p1 != 0:
        if wp <= _SHORT_PREC:
            _read_limbs(_LOG_SHORT_COARSE, Int(p1), _SHORT_LIMBS, wn, work)
        else:
            _read_limbs(_LOG_LONG_COARSE, Int(p1), _LONG_LIMBS, wn, work)
        t[wn] += _add_limbs(t, work, wn)
        error += 1
    if p2 != 0:
        if wp <= _SHORT_PREC:
            _read_limbs(_LOG_SHORT_FINE, Int(p2), _SHORT_LIMBS, wn, work)
        else:
            _read_limbs(_LOG_LONG_FINE, Int(p2), _LONG_LIMBS, wn, work)
        t[wn] += _add_limbs(t, work, wn)
        error += 1
    # Add (exp - 1) ln 2.
    var k = exp - 1
    var negative = False
    var ln2 = work
    _read_limbs(_LN2_VALUE, 0, _LONG_LIMBS, wn, ln2)
    if k > 0:
        ln2[wn] = _multiply_by_limb(_limb_slice(ln2, 0, wn), UInt64(k))
        t[wn] += _add_limbs(t, ln2, wn) + ln2[wn]
        error += UInt64(k)
    elif k < 0:
        ln2[wn] = _multiply_by_limb(_limb_slice(ln2, 0, wn), UInt64(-k))
        negative = _absolute_difference(t, ln2, wn + 1)
        error += UInt64(-k)
    tn += Int(t[wn] != 0)
    var truncation = _Radius.power_of_two(-r * (2 * big_n + 1) + 1) if used_series else _Radius.zero()
    return _fixed_ball(t, tn, wn, negative, 0, error, truncation, prec)
