"""Floor square roots with remainders: native up to 256 bits, beyond that
Zimmermann's Karatsuba square root on 64-bit limbs."""

from std.bit import count_leading_zeros
from std.os import abort
from std.math import sqrt
from .value import Integer
from ._division import _load_limbs, _store_words, _divide_limbs
from ._limbs import (
    _LimbBuffer, _limb_slice, _used, _compare, _add_limbs, _subtract_limbs, _add_one, _subtract_one, _multiply_limb_into, _multiply_full,
)
from ..common._sizes import _checked_count


def _isqrt_native(n: UInt128) -> UInt128:
    """floor(sqrt(n)): a Float64 estimate, one Newton step, then a final
    correction of at most a few units."""
    if not n:
        return 0
    comptime top = UInt128(UInt64.max)
    var estimate = sqrt(n.cast[DType.float64]())
    var root = top if estimate >= 18446744073709551615.0 else UInt128(estimate.cast[DType.uint64]())
    if root:
        root = min((root + n // root) >> 1, top)
    while root * root > n:
        root -= 1
    while root < top and (root + 1) * (root + 1) <= n:
        root += 1
    return root


@always_inline
def _limb_square_root(u: UInt64) -> Tuple[UInt64, Bool]:
    """floor(sqrt(u * 2**64)) and whether the root is inexact, for
    2**62 <= u < 2**64 (the root has 64 bits).

    The hardware Float64 root of u, scaled by 2**32, is within about 3 * 2**11
    units: u and its root each round by at most 2**-53, relatively. One Newton
    step adds (N - s**2) / (2 s), whose Float64 value is within far less than
    a unit of the remaining error (the step's own error, (s* - s)**2 / 2s,
    is below 2**-40); its reciprocal factor does not wait for the remainder.
    A last exact correction moves the root by at most one unit."""
    var radicand = UInt128(u) << 64
    var estimate = sqrt(u.cast[DType.float64]()) * 4294967296.0
    var half_inverse = 0.5 / estimate
    var root = UInt64.max if estimate >= 18446744073709551615.0 else estimate.cast[DType.uint64]()
    # The signed remainder, below 2**77 in magnitude; its low 32 bits do not
    # matter to the step.
    var rest = (radicand - UInt128(root) * UInt128(root)).cast[DType.int128]()
    var step = (rest >> 32).cast[DType.int64]().cast[DType.float64]() * 4294967296.0 * half_inverse
    var corrected = Int128(root) + Int128(Int(step + 0.5) if step >= 0 else -Int(0.5 - step))
    var top = Int128(UInt64.max)
    root = max(Int128(1) << 63, min(corrected, top)).cast[DType.uint64]()
    rest = (radicand - UInt128(root) * UInt128(root)).cast[DType.int128]()
    if rest < 0:
        root -= 1
        rest += 2 * Int128(root) + 1
    elif rest > 2 * Int128(root):
        rest -= 2 * Int128(root) + 1
        root += 1
    return (root, rest != 0)


def _wide_magnitude(a: Integer) -> UInt256:
    """The magnitude of an Integer of at most 256 bits, natively."""
    if a._storage.isa[Int64]():
        return UInt256(UInt64(abs(a._storage[Int64])))
    # Four limbs from the words at once, not a storage dispatch per word.
    var small = a._inline_words()
    var limbs = Array[UInt64, 4](fill=0)
    _load_limbs(a._words_span(small), 0, Span(limbs))
    var n = UInt256(limbs[0])
    for i in range(1, 4):
        n |= UInt256(limbs[i]) << UInt256(64 * i)
    return n


def _sqrt_rem_native(n: UInt256) -> Tuple[UInt128, UInt256]:
    """`(s, n - s**2)` for `s = floor(sqrt(n))`, in native integers.

    Up to 128 bits, `_isqrt_native`. Beyond, one step of the Karatsuba square
    root (see `_sqrt_rem`) with b = 2**k and k = floor((bits + 1) / 4), from
    32 to 64: the top part n >> 2k has at most 128 bits, so its root s' is
    below 2**64 and r' <= 2 s'. Then r' b + a1 < 2**129, and its quotient by
    2 s' is that of (r' b + a1) >> 1 by s', which fits 128 bits; the dropped
    low bit returns in the remainder. q <= b keeps q**2 within 2**128.
    """
    if not n >> 128:
        var small = UInt128(n)
        var root = _isqrt_native(small)
        return (root, UInt256(small - root * root))
    var bits = 256 - Int(count_leading_zeros(n))
    var k = UInt256((bits + 1) // 4)
    var mask = (UInt256(1) << k) - 1
    var top = UInt128(n >> (k + k))
    var high = _isqrt_native(top)
    var numerator = (UInt256(top - high * high) << k) | ((n >> k) & mask)
    var half = UInt128(numerator >> 1)
    var q = half // high
    var u = ((half - q * high) << 1) | UInt128(numerator & 1)
    var root = (UInt256(high) << k) + UInt256(q)
    var rest = (UInt256(u) << k) + (n & mask)
    var square = UInt256(q) * UInt256(q)
    if rest >= square:
        return (UInt128(root), rest - square)
    return (UInt128(root - 1), rest + 2 * root - 1 - square)


comptime _STACK_ROOT = 128
"""Keep scratch for radicands up to 5,760 bits on the stack."""


@always_inline
def _correct_remainder(root: ImmSpan[UInt64, _], digits: MutSpan[UInt64, _]) -> UInt64:
    """Add 2 * root + 1 after lowering the trial root by one.

    The input remainder has an implicit high limb of -1. The corrected
    remainder is between zero and twice the new root.
    """
    var high = _multiply_limb_into[add=True](digits, root, 2)
    high += _add_one(_limb_slice(digits, 0, len(root)), 1)
    debug_assert(high == 1 or high == 2)
    return high - 1


def _dc_sqrt_rem(
    root: MutSpan[UInt64, _], digits: MutSpan[UInt64, _],
    q: MutSpan[UInt64, _],
) raises -> UInt64:
    """The floor root of x[0, 2n) into s[0, n), the remainder's low n limbs
    into x[0, n); returns its high limb, 0 or 1 (the remainder is at most 2s).
    Needs x[2n - 1] >= 2**62, and q of n limbs for quotients and squares.

    As `_sqrt_rem` describes (Zimmermann, Karatsuba Square Root, INRIA
    Research Report 3805, 1999), on limbs and in place: with l = n // 2 and
    h = n - l, the top 2h limbs give
    (s', r') into s[l, n) and x[2l, n + l), so x[l, n + l) holds r' B**l + a1.
    s' >= B**h / 2 is a normalized divisor, so the quotient by 2 s' comes from
    the quotient Q by s', halved: the odd bit adds s' to the remainder. q**2
    reuses the quotient storage after the low root limbs have been written.
    """
    var n = len(root)
    if len(digits) != 2 * n:
        abort("Internal square root requires exactly two input limbs per result limb.")
    # The caller starts at three or more limbs. Halving rounds up,
    # so every recursion ends with exactly two limbs.
    debug_assert(n >= 2)
    if n == 2:
        var value = UInt256(0)
        for i in range(4):
            value |= UInt256(digits[i]) << UInt256(64 * i)
        var native = _sqrt_rem_native(value)
        root[0] = UInt64(native[0])
        root[1] = UInt64(native[0] >> 64)
        digits[0] = UInt64(native[1])
        digits[1] = UInt64(native[1] >> 64)
        return UInt64(native[1] >> 128)
    var l = n // 2
    var h = n - l
    var upper = _limb_slice(root, l, n)
    var high = _dc_sqrt_rem(upper, _limb_slice(digits, 2 * l, len(digits)), q)
    var rem = _limb_slice(digits, 2 * l, n + l)
    if high:
        # r' >= B**h: divide (r' - s') B**l + a1 instead, and count B**l more.
        _ = _subtract_limbs(rem, upper, h)
        if _compare(rem, upper, h) == 0:
            # r' = 2s'. With b = B**l the input is (s'+1)**2 b**2
            # minus 1 through b**2. Its root is (s'+1)b - 1, since
            # b**2 <= 2(s'+1)b - 1. Avoid forming the overflowing trial
            # root. The trial remainder is a1 b + a0 - b**2.
            _limb_slice(root, 0, l).fill(UInt64.max)
            _limb_slice(digits, 2 * l, n).fill(UInt64.max)
            return _correct_remainder(root, digits)
    elif not _used(rem):
        # The top part is a square. Since a1 < B**l <= 2s', q is zero
        # and a1 B**l + a0 is already in place as the remainder.
        _limb_slice(root, 0, l).fill(0)
        return 0
    digits[l + n] = 0
    var dividend = _limb_slice(digits, l, l + n + 1)
    _divide_limbs(dividend, upper, q)
    # r' < 2s' now, so Q < 2 B**l and Q >> 1 fits in l limbs.
    q[l] += high
    var odd = q[0] & 1
    for i in range(l):
        root[i] = (q[i] >> 1) | (q[i + 1] << 63)
    var rest_high = 0
    if odd:
        rest_high = Int(_add_limbs(dividend, upper, h))
    # The remainder u B**l + a0 - q**2 sits in x[0, n) and rest_high.
    var borrow: UInt64
    if l == 1:
        # q has one limb at n == 3. Subtract its native square directly.
        var q0 = UInt128(root[0])
        var square = q0 * q0
        var low = UInt128(digits[0]) | (UInt128(digits[1]) << 64)
        borrow = UInt64(low < square)
        low -= square
        digits[0] = UInt64(low)
        digits[1] = UInt64(low >> 64)
    else:
        _ = _multiply_full(root, l, root, l, q, square=True)
        borrow = _subtract_limbs(digits, q, 2 * l)
    if h > l:
        borrow = _subtract_one(_limb_slice(digits, 2 * l, n), borrow)
    rest_high -= Int(borrow)
    if rest_high < 0:
        _ = _subtract_one(root, 1)
        return _correct_remainder(root, digits)
    return UInt64(rest_high)


def _sqrt_rem(a: Integer, shift: Int = 0) raises -> Tuple[Integer, Integer]:
    """`(s, a 2**shift - s**2)` for `s = floor(sqrt(a 2**shift))`, nonnegative
    `a` and `shift`: the shift happens as the words load, not in an Integer.

    Zimmermann's Karatsuba square root (Brent and Zimmermann, Modern Computer
    Arithmetic, Algorithm 1.12). Write a = (a3 b + a2) b**2 + a1 b + a0 with
    a3 >= b / 4. With (s', r') the root and remainder of a3 b + a2, and (q, u)
    the quotient and remainder of (r' b + a1) / (2 s'), s = s' b + q has the
    remainder u b + a0 - q**2. Since s' >= b / 2, q <= b and q**2 <= 2 s - 1,
    so a negative remainder needs one correction: s - 1, with r + 2 s - 1.

    Up to 256 bits natively; beyond, on 64-bit limbs in bounded buffers
    (`_dc_sqrt_rem`), after shifting a left by 2k bits so that its top limb
    is at least 2**62. With 4**k a = S**2 + R and s0 = S mod 2**k, the root is
    S >> k and the remainder (R + 2 S s0 - s0**2) / 4**k.
    """
    if not a:
        return (Integer(0), Integer(0))
    var bits = a.magnitude_bit_length() + shift
    if bits <= 256:
        var native = _sqrt_rem_native(_wide_magnitude(a) << UInt256(shift))
        return (
            Integer._from_wide_magnitude128(native[0]),
            Integer._from_wide_magnitude256(native[1]),
        )
    var n = (bits + 127) // 128
    var k = (128 * n - bits) // 2
    var size = _checked_count(n, 32)
    var radicand = _LimbBuffer[2 * _STACK_ROOT]()
    var result = _LimbBuffer[_STACK_ROOT]()
    var scratch = _LimbBuffer[_STACK_ROOT]()
    var x = radicand.allocate(2 * size)
    var s = result.allocate(size)
    var q = scratch.allocate(size)
    var small = a._inline_words()
    _load_limbs(a._words_span(small), shift + 2 * k, x)
    var high = UInt128(_dc_sqrt_rem(s, x, q))
    if k:
        var s0 = s[0] & ((UInt64(1) << UInt64(k)) - 1)
        high += UInt128(_multiply_limb_into[add=True](x, s, 2 * s0))
        var square = UInt128(s0) * UInt128(s0)
        var pair = Array[UInt64, 2](fill=0)
        pair[0] = UInt64(square)
        pair[1] = UInt64(square >> 64)
        var borrow = _subtract_limbs(x, Span(pair), 2)
        high -= UInt128(_subtract_one(_limb_slice(x, 2, n), borrow))
    x[n] = UInt64(high)
    var root_owner = Integer._Shared.uninitialized(2 * n, False)
    var root = Integer._from_product[False](root_owner^, _store_words(s, k, root_owner[].words.span()))
    var whole = (2 * k) // 64
    var rest_owner = Integer._Shared.uninitialized(2 * (n + 1 - whole), False)
    var rest_used = _store_words(_limb_slice(x, whole, n + 1), 2 * k - 64 * whole, rest_owner[].words.span())
    var rest = Integer._from_product[False](rest_owner^, rest_used)
    return (root^, rest^)
