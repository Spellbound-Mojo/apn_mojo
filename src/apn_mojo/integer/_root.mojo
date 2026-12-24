"""Integer k-th roots for k >= 3.

Zimmermann's root on 64-bit limbs (Brent and Zimmermann, Modern Computer
Arithmetic, Cambridge University Press, 2010, chapter 1). From the floor
root S of a prefix of the radicand, one Newton step on the remainder gives the
next b bits: their quotient by k S**(k - 1). The root's bits grow from a
seed, roughly doubling per level. Radicands of up to 256 bits and seeds whose
powers fit 256 bits use native Newton steps on the exact residual from a
Float64 estimate, with overflow-checked powers. Each level certifies its
root before the next step. Decrease S while S**k exceeds the prefix. Since
(S + 1)**k - S**k > k S**(k - 1), only a remainder above k S**(k - 1) can
require computing (S + 1)**k. The book's bound gives at most one correction
per level, but exactness depends neither on it nor on the seed.
"""

from std.bit import count_leading_zeros
from std.collections import Array
from std.builtin.builtin_slice import ContiguousSlice
from std.math import exp2, log2
from std.memory import bitcast
from std.sys import bit_width_of
from .value import Integer
from ._division import _load_limbs, _store_words
from ._square_root import _wide_magnitude
from ._limbs import (
    _add_one, _compare_used, _divide_normalized, _multiply_by_limb, _multiply_limbs, _power_limbs,
    _shift_left_limbs, _shift_right_limbs, _subtract_limbs, _subtract_one, _used,
)

comptime _ESTIMATE_SHIFT_LIMIT = 960
"""Exclusive shift bound for a 64-bit leading word in Float64."""

comptime _REFINED_SEED_BITS = 48
"""Seed bits when the estimate can take a Float64 Newton step."""

comptime _LIMB_SEED_BITS = 30
"""Shorter seed for degrees where the Newton step may overflow Float64."""

comptime _BITWISE_ROOT_BITS = 11
"""Roots of radicands up to 64 bits shorter than this take one power per bit,
about 114 + 27 cycles a bit (measured), instead of an estimate and its
certification, about 410 cycles: a chain of Float64 operations."""

comptime _MAX_LEVELS = 64
"""Schedule entries: the root's bit count about halves per level."""

comptime _STACK_INPUT = 64
"""Radicands up to 4,096 bits fit all root buffers on the stack."""


struct _RootBuffer[capacity: Int]:
    """Independently owned scratch with a stack fast path."""

    var local: Array[UInt64, Self.capacity]
    var heap: List[UInt64]

    @always_inline
    def __init__(out self):
        self.local = Array[UInt64, Self.capacity](uninitialized=True)
        self.heap = List[UInt64]()

    @always_inline
    def allocate(mut self, size: Int) -> MutSpan[UInt64, origin_of(self.local, self.heap[0])]:
        if size <= Self.capacity:
            return Span(self.local)[:size]
        self.heap = List[UInt64](unsafe_uninit_length=size)
        return Span(self.heap)


def _schedule(xnb: Int, k: Int, mut sizes: Array[Int, _MAX_LEVELS]) -> Int:
    """sizes[0] = xnb, then the bit counts less one of each level's root down
    to one the seed settles; returns that level's index. A level from c + 1 to
    x + 1 bits keeps the book's bound of one correction when c is at least
    (x + log2 k) / 2; logk is ceil(log2 k) + 1, a margin over it."""
    var logk = 1 + 64 - Int(count_leading_zeros(UInt64(k - 1)))
    # The residual shift is below k. Through the shift limit, longer
    # estimates always get a Float64 Newton step. Native certification
    # can handle even larger seeds when their powers fit in 256 bits.
    var seed_bits = _REFINED_SEED_BITS if k <= _ESTIMATE_SHIFT_LIMIT else _LIMB_SEED_BITS
    var limit = 256 // k - 1 if k <= 256 // _REFINED_SEED_BITS else seed_bits - 1
    sizes[0] = xnb
    var level = 0
    while sizes[level] > limit:
        var x = sizes[level]
        sizes[level + 1] = (x + logk) // 2 if x > logk else x - 1
        level += 1
    return level


@always_inline
def _power_of_two(n: Int) -> Float64:
    """2**n exactly, for -1022 <= n <= 1023, from its bits: Mojo's exp2 is not
    exact at integers."""
    return bitcast[DType.float64](UInt64(1023 + n) << 52)


def _float_power(base: Float64, exponent: Int) -> Float64:
    """base ** exponent by squarings."""
    var result = 1.0
    var factor = base
    var e = exponent
    while e:
        if e & 1:
            result *= factor
        e >>= 1
        if e:
            factor *= factor
    return result


def _root_estimate(leading: UInt64, nb: Int, k: Int, t: Int) -> UInt128:
    """A Float64 estimate of the k-th root of u >> k t, for u of nb bits whose
    leading 64 bits (all of them, below 64) are leading. The exponent splits so
    that the root taken, c of z = leading 2**rest, lies below 2**(1 + 64 / k):
    long radicands lose no accuracy to it. Mojo's exp2 and log2 give c to
    about 2**-31 (measured), within a unit for roots of up to 28 bits; longer
    ones take one Newton step in Float64, to about 2**-50, while z stays a
    Float64 (rest below 960)."""
    var shift = max(nb - 64, 0)
    var whole = shift // k
    var rest = shift - whole * k
    var c = exp2((log2(Float64(leading)) + Float64(rest)) / Float64(k))
    if (nb - 1) // k - t >= 28 and rest < _ESTIMATE_SHIFT_LIMIT:
        var z = Float64(leading) * _power_of_two(rest)
        c += (z / _float_power(c, k - 1) - c) / Float64(k)
    var estimate = c * _power_of_two(whole - t)
    if estimate < 4.0e18:
        # The hardware conversion, not the 128-bit one's library call.
        return UInt128(estimate.cast[DType.int64]())
    return estimate.cast[DType.uint128]()


@always_inline
def _checked_multiply[dtype: DType](a: Scalar[dtype], b: Scalar[dtype]) -> Tuple[Scalar[dtype], Bool]:
    """(a b, False) when the product fits the type, else (0, True). Only bit
    lengths summing to one past the width need more than the lengths: one
    factor then fits half the width, and the other splits there."""
    comptime width = bit_width_of[dtype]()
    comptime half = width // 2
    if not a or not b:
        return (0, False)
    var a_bits = width - Int(count_leading_zeros(a))
    var b_bits = width - Int(count_leading_zeros(b))
    if a_bits + b_bits <= width:
        return (a * b, False)
    if a_bits + b_bits > width + 1:
        return (0, True)
    var split = Scalar[dtype](half)
    var narrow = a if a_bits <= half else b
    var wide = b if a_bits <= half else a
    var high = (wide >> split) * narrow
    if high >> split:
        return (0, True)
    var low = (wide & ((Scalar[dtype](1) << split) - 1)) * narrow
    var total = (high << split) + low
    if total < low:
        return (0, True)
    return (total, False)


@always_inline
def _multiply[dtype: DType, checked: Bool](a: Scalar[dtype], b: Scalar[dtype]) -> Tuple[Scalar[dtype], Bool]:
    """_checked_multiply, or the plain product where the caller knows it fits."""
    comptime if checked:
        return _checked_multiply(a, b)
    else:
        return (a * b, False)


def _native_power[dtype: DType, checked: Bool](base: Scalar[dtype], exponent: Int) -> Tuple[Scalar[dtype], Bool]:
    """(base ** exponent, False) by squarings when the power fits the type,
    else (0, True)."""
    var result = Scalar[dtype](0)
    var started = False
    var factor = base
    var e = exponent
    while True:
        if e & 1:
            if started:
                var product = _multiply[dtype, checked](result, factor)
                if product[1]:
                    return product
                result = product[0]
            else:
                result = factor
                started = True
        e >>= 1
        if not e:
            return (result, False)
        var square = _multiply[dtype, checked](factor, factor)
        if square[1]:
            return square
        factor = square[0]


def _to_float[dtype: DType](value: Scalar[dtype]) -> Float64:
    """value as a Float64, from its leading 64 bits."""
    var bits = bit_width_of[dtype]() - Int(count_leading_zeros(value))
    if bits <= 64:
        return UInt64(value).cast[DType.float64]()
    return UInt64(value >> Scalar[dtype](bits - 64)).cast[DType.float64]() * _power_of_two(bits - 64)


def _ratio[dtype: DType](a: Scalar[dtype], b: Scalar[dtype]) -> Scalar[dtype]:
    """About floor(a / b), below 2**128, from Float64 values of both; 0 when
    a < b."""
    if a < b:
        return 0
    return Scalar[dtype]((_to_float(a) / _to_float(b)).cast[DType.uint128]())


def _below_next_power(prefix: Float64, power: Float64, s: Float64, k: Int) -> Bool:
    """Whether prefix < (s + 1)**k is certain, from Float64 values of prefix
    and power = s**k (s >= 2), each within 2**-52 relatively: when
    prefix / power falls below (1 + 1 / s)**k by more than either side's
    rounding. Correctly rounded operations err by at most 2**-53 each: the
    ratio by under 2**-50.9 in all; the base 1 + 1 / s by 1.5 2**-52 (with s
    itself rounded), so its k-th power by k 1.5 2**-52 plus 2**-53 for each of
    at most 2 log2 k products. The margin, (k + 64) 2**-50, exceeds their sum
    for every k up to 2**20; an overflowing power is infinite and passes."""
    if k > 1 << 20:
        return False
    var growth = _float_power(1.0 + 1.0 / s, k)
    return prefix / power < growth * (1.0 - Float64(k + 64) * _power_of_two(-50))


@always_inline
def _leading_word(x: ImmSpan[UInt64, _], shift: Int) -> UInt64:
    """Low word of x >> shift when the highest bit is at shift + 63."""
    var i = shift >> 6
    var bits = UInt64(shift & 63)
    if bits:
        return (x[i] >> bits) | (x[i + 1] << (64 - bits))
    return x[i]


@always_inline
def _leading(x: ImmSpan[UInt64, _], n: Int) -> Tuple[Float64, Int]:
    """x[:n] (n >= 1, top limb nonzero) as (f, e) with x near f 2**e."""
    if n == 1:
        return (x[0].cast[DType.float64](), 0)
    var shift = 64 * (n - 1) - Int(count_leading_zeros(x[n - 1]))
    return (_leading_word(x, shift).cast[DType.float64](), shift)


def _native_certify[dtype: DType, checked: Bool = True](
    var s: Scalar[dtype], prefix: Scalar[dtype], k: Int, low: Scalar[dtype], high: Scalar[dtype],
) -> Tuple[Scalar[dtype], Scalar[dtype], Scalar[dtype]]:
    """As _certify, natively, for the root of prefix in [low, high], a root
    below 2**128: (root, remainder, k root**(k - 1), saturated at the type's
    maximum). A gap of more than k s**(k - 1) moves s by Newton's correction,
    the gap's quotient by k s**(k - 1): from an estimate off by 2**-31
    relatively, two steps reach the root's unit. A power past the type takes
    the same step from Float64 values, s (1 - prefix / s**k) / k, or s >> 52
    if that is larger. Upward steps stay below the least value known to be
    too large, and s is the root once s + 1 is that value: for small roots of
    high degrees, where the gap overstates the distance, steps would
    otherwise cycle. Unchecked, the caller knows every power fits."""
    var upper = high + 1
    while True:
        var w = _native_power[dtype, checked](s, k - 1)
        var power = _multiply[dtype, checked](w[0], s) if not w[1] else w
        if power[1] or power[0] > prefix:
            upper = s
            var step = Scalar[dtype](1)
            if power[1]:
                # Below 2**-52 the Float64 step is noise, and s may be millions
                # of units above a root just under the type's limit: at least
                # s >> 52 then reaches below the root, from where one step on
                # the exact residual lands within a unit.
                var root = _to_float(s)
                var guess = root * (1.0 - _to_float(prefix) / _float_power(root, k)) / Float64(k)
                step = max(Scalar[dtype](guess.cast[DType.uint128]()) if guess >= 1.0 else 1, s >> 52)
            else:
                var kw = _multiply[dtype, checked](w[0], Scalar[dtype](k))
                if not kw[1]:
                    step = max(_ratio(power[0] - prefix, kw[0]), 1)
            s = max(s - step, low)
            continue
        var rest = prefix - power[0]
        var kw = _multiply[dtype, checked](w[0], Scalar[dtype](k))
        if kw[1]:
            # k s**(k - 1) exceeds any remainder.
            return (s, rest, Scalar[dtype].max)
        if rest <= kw[0] or s + 1 == upper:
            return (s, rest, kw[0])
        var step = _ratio(rest, kw[0])
        if step > 1:
            s = min(s + step, upper - 1)
            continue
        if _below_next_power(_to_float(prefix), _to_float(power[0]), _to_float(s), k):
            return (s, rest, kw[0])
        var next = _native_power[dtype, checked](s + 1, k)
        if next[1] or next[0] > prefix:
            return (s, rest, kw[0])
        s += 1


@always_inline
def _store_native(value: UInt256, target: MutSpan[UInt64, _]) -> Int:
    """value's four limbs into target; the length without leading zero limbs."""
    var words = target[:4]
    comptime for i in range(4):
        words[i] = UInt64(value >> UInt256(64 * i))
    return _used(words)


def _certify(
    root: MutSpan[UInt64, _], mut sn: Int, digits: ImmSpan[UInt64, _], nb: Int, k: Int, t: Int,
    division: MutSpan[UInt64, _], denom_size: Int, product: MutSpan[UInt64, _], other: MutSpan[UInt64, _],
) raises -> Tuple[Int, Int]:
    """Make root[:sn] the floor k-th root of p = digits >> (k * t):
    down while s**k > p, and up while p - s**k exceeds k s**(k - 1) and
    (s + 1)**k <= p, unless a step down showed s + 1 too large. Leaves the
    remainder p - s**k in the dividend and k s**(k - 1) in the divisor.
    Return their lengths. At t == 0 only the zero test on the first
    result is meaningful, and the buffers need no further updates."""
    # The quotient has already been consumed. Use the division scratch
    # for a shifted prefix and read the original digits on the last step.
    var shift = k * t
    var pn = (nb - shift + 63) // 64
    var work_start = denom_size + len(digits) + 1
    var prefix = division[work_start:]
    if shift:
        _shift_right_limbs(digits.unsafe_ptr(), len(digits), shift, prefix.unsafe_ptr(), pn)
    var p = prefix.as_imm() if shift else digits
    var derivative = division[:denom_size]
    var rest = division[denom_size:work_start]
    var s = root.unsafe_ptr()
    var w = derivative.unsafe_ptr()
    var q = product.unsafe_ptr()
    var above = False
    while True:
        var wn = _power_limbs(root[:sn], k - 1, derivative, other)
        var qn = _multiply_limbs(derivative[:wn], root[:sn], product)
        var order = _compare_used(q, qn, p.unsafe_ptr(), pn)
        if order > 0:
            _ = _subtract_one(s, sn, 1)
            sn = _used(root, sn)
            above = True
            continue
        # At the last step an exact power or a step down already proves
        # the answer. No next dividend or derivative is needed.
        if not t and (order == 0 or above):
            return (Int(order != 0), 0)
        for i in range(pn):
            rest[i] = p[i]
        var borrow = _subtract_limbs(rest.unsafe_ptr(), q, qn)
        _ = _subtract_one(rest[qn:].unsafe_ptr(), pn - qn, borrow)
        var rn = _used(rest, pn)
        var carry = _multiply_by_limb(w, wn, UInt64(k))
        if carry:
            derivative[wn] = carry
            wn += 1
        if above or _compare_used(rest.unsafe_ptr(), rn, w, wn) <= 0:
            return (rn, wn)
        # (s + 1)**k - s**k may still exceed the remainder; Float64 values of p
        # and s**k settle most cases without (s + 1)**k.
        var pf = _leading(p, pn)
        var qf = _leading(product, qn)
        var sf = _leading(root, sn)
        if pf[1] - qf[1] < _ESTIMATE_SHIFT_LIMIT and sf[1] < _ESTIMATE_SHIFT_LIMIT:
            var scale = _power_of_two(pf[1] - qf[1])
            if _below_next_power(pf[0] * scale, qf[0], sf[0] * _power_of_two(sf[1]), k):
                return (rn, wn)
        var top = _add_one(s, sn, 1)
        if top:
            root[sn] = top
            sn += 1
        var tn = _power_limbs(root[:sn], k, product, other)
        if _compare_used(q, tn, p.unsafe_ptr(), pn) <= 0:
            continue
        _ = _subtract_one(s, sn, 1)
        sn = _used(root, sn)
        return (rn, wn)


def _integer_root(magnitude: Integer, degree: Int) raises -> Tuple[Integer, Bool]:
    """(floor(magnitude ** (1 / degree)), whether that root is exact), for
    magnitude >= 2 and 3 <= degree < magnitude.magnitude_bit_length()."""
    var k = degree
    var nb = magnitude.magnitude_bit_length()
    # The root has xnb + 1 bits.
    var xnb = (nb - 1) // k
    if nb <= 256:
        var value = _wide_magnitude(magnitude)
        if nb <= 64 and xnb < _BITWISE_ROOT_BITS:
            # A short root's bits from the top, one power each, chosen by
            # selects rather than branches, so varying radicands cost the
            # same. Powers of roots of at most xnb + 1 bits fit 128 bits:
            # 2**(k (xnb + 1)) <= 2**(nb - 1 + k) <= 2**127.
            var x = UInt128(value)
            var root = UInt128(1) << UInt128(xnb)
            var root_power = UInt128(1) << UInt128(k * xnb)
            for bit in range(xnb - 1, -1, -1):
                var trial = root | (UInt128(1) << UInt128(bit))
                var power = _native_power[DType.uint128, False](trial, k)[0]
                var fits = power <= x
                root = trial if fits else root
                root_power = power if fits else root_power
            return (Integer(UInt64(root)), root_power == x)
        var low = UInt256(1) << UInt256(xnb)
        var leading = UInt64(value >> UInt256(max(nb - 64, 0)))
        var estimate = min(max(UInt256(_root_estimate(leading, nb, k, 0)), low), low + (low - 1))
        if nb <= 64:
            # Every power of a root of at most xnb + 1 bits fits 128 bits.
            var short = _native_certify[checked=False](
                UInt128(estimate), UInt128(value), k, UInt128(low), UInt128(low + (low - 1))
            )
            return (Integer(UInt64(short[0])), short[1] == 0)
        var native = _native_certify(estimate, value, k, low, low + (low - 1))
        return (Integer._from_wide_magnitude128(UInt128(native[0])), native[1] == 0)
    # _schedule writes every entry from zero through the returned level.
    var sizes = Array[Int, _MAX_LEVELS](uninitialized=True)
    var level = _schedule(xnb, k, sizes)
    var un = (nb + 63) // 64
    var rootn = (xnb + 64) // 64
    # The trial root, including the upper probe, is at most 2**(xnb+1).
    # Its k-th power has at most nb + k bits. Allow a zero high limb
    # for multiplication, and one more for the derivative's factor k.
    var big = un + (k + 63) // 64 + 1
    var denom_size = big + 1
    # Shifting a prefix remainder by b <= t fits in nb bits. Reserve
    # one high limb for the shift and the normalized division suffix.
    var wide = un + 1
    var work_start = denom_size + wide
    comptime max_big = 2 * _STACK_INPUT + 1
    comptime max_division = max_big + 1 + _STACK_INPUT + 1 + 2 * (_STACK_INPUT + 2)
    # Inputs, root and the two power outputs need distinct origins.
    # The three ranges inside division are always borrowed together.
    var input_space = _RootBuffer[_STACK_INPUT]()
    var root_space = _RootBuffer[(_STACK_INPUT + 2) // 3 + 2]()
    var other_space = _RootBuffer[max_big]()
    var product_space = _RootBuffer[max_big]()
    var division_space = _RootBuffer[max_division]()
    var digits = input_space.allocate(un)
    var root_digits = root_space.allocate(max(rootn + 2, 4))
    var other = other_space.allocate(big)
    var product = product_space.allocate(big)
    var division = division_space.allocate(work_start + 2 * (wide + 1))
    var dividend = division[denom_size:work_start]
    var derivative = division[:denom_size]
    var u = digits.unsafe_ptr()
    var s = root_digits.unsafe_ptr()
    var w = derivative.unsafe_ptr()
    var small = magnitude._inline_words()
    _load_limbs(magnitude._words_span(small), 0, digits)
    # The root of u >> (k * t) has sizes[level] + 1 bits.
    var t = xnb - sizes[level]
    var low = UInt128(1) << UInt128(sizes[level])
    var leading = _leading_word(digits, nb - 64)
    var estimate = min(max(_root_estimate(leading, nb, k, t), low), low + (low - 1))
    var sn = 1
    var rn: Int
    var wn: Int
    if k * (sizes[level] + 1) <= 256:
        # The prefix fits 256 bits. The full input is larger, so at
        # least one level follows this native seed.
        var p = division[work_start:work_start + 4]
        _shift_right_limbs(u, un, k * t, p.unsafe_ptr(), 4)
        var prefix = UInt256(0)
        comptime for i in range(4):
            prefix |= UInt256(p[i]) << UInt256(64 * i)
        var native = _native_certify(UInt256(estimate), prefix, k, UInt256(low), UInt256(low + (low - 1)))
        sn = _store_native(native[0], root_digits)
        rn = _store_native(native[1], dividend)
        wn = _store_native(native[2], derivative)
    else:
        # Certify the full input directly when there is no refinement.
        root_digits[0] = UInt64(estimate)
        var certified = _certify(root_digits, sn, digits, nb, k, t, division, denom_size, product, other)
        rn = certified[0]
        wn = certified[1]
    while level:
        # The dividend: the remainder followed by the b bits of u below the
        # current prefix.
        var b = sizes[level - 1] - sizes[level]
        var bn = (b + 63) // 64
        # A nonzero remainder fills at least bn limbs after the shift.
        # A zero remainder leaves old dividend data to clear explicitly.
        var nn = bn
        if rn:
            nn = _shift_left_limbs(dividend.unsafe_ptr(), rn, b)
        else:
            dividend[:bn].fill(0)
        _shift_right_limbs(u, un, k * t - b, other.unsafe_ptr(), bn)
        if b & 63:
            other[bn - 1] &= (UInt64(1) << UInt64(b & 63)) - 1
        for i in range(bn):
            dividend[i] |= other[i]
        nn = _used(dividend[:nn])
        # The next b root bits: the quotient by k s**(k - 1), below 2**b.
        sn = _shift_left_limbs(s, sn, b)
        if _compare_used(dividend.unsafe_ptr(), nn, w, wn) >= 0:
            var numerator = ContiguousSlice(denom_size, denom_size + nn, None)
            var denominator = ContiguousSlice(0, wn, None)
            var q, _, _ = _divide_normalized(division, work_start, numerator, denominator)
            var qn = _used(q)
            if qn > bn or (qn == bn and (b & 63) != 0 and q[bn - 1] >> UInt64(b & 63) != 0):
                # Saturate to b ones, preserving the root bits above them.
                root_digits[:b // 64].fill(UInt64.max)
                if b & 63:
                    root_digits[bn - 1] |= (UInt64(1) << UInt64(b & 63)) - 1
            else:
                for i in range(qn):
                    root_digits[i] |= q[i]
        level -= 1
        t = xnb - sizes[level]
        var certified = _certify(root_digits, sn, digits, nb, k, t, division, denom_size, product, other)
        rn = certified[0]
        wn = certified[1]
    var root: Integer
    if sn == 1:
        root = Integer(root_digits[0])
    elif sn == 2:
        root = Integer._from_wide_magnitude128((UInt128(root_digits[1]) << 64) | UInt128(root_digits[0]))
    else:
        var owner = Integer._Shared.uninitialized(2 * sn, False)
        var used = _store_words(root_digits[:sn], 0, owner[].words.span())
        root = Integer._from_product[False](owner^, used)
    return (root^, rn == 0)
