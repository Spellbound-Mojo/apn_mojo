"""Arithmetic on little-endian 64-bit limbs for integer and fixed-point
kernels. Callers own all scratch storage."""

from std.collections import Array
from std.os import abort
from std.bit import count_leading_zeros, pop_count
from std.builtin.builtin_slice import ContiguousSlice
from ._division import _divide_ranges, _divide_by_limb_in_place
from ._multiplication import _multiply_with_scratch, _product_scratch_size


struct _LimbBuffer[capacity: Int]:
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


@always_inline
def _limb_slice[mutable: Bool, //, origin: Origin[mut=mutable]](
    limbs: Span[UInt64, origin], start: Int, end: Int,
) -> Span[UInt64, origin]:
    """Borrow [start, end) with nonnegative indices and the original origin.

    Mojo 1.3 emits an out-of-line general slice check per row in the
    factorial and gamma loops. Check this narrower contract inline.
    """
    if start < 0 or end < start or end > len(limbs):
        abort("Internal limb range out of bounds.")
    # SAFETY: 0 <= start <= end <= len(limbs), also for an empty prefix.
    return limbs.unsafe_subspan(offset=start, length=end - start)


@always_inline
def _add_limbs(x: Pointer[mut=True, UInt64, _], y: Pointer[mut=False, UInt64, _], n: Int) -> UInt64:
    """x[0, n) += y[0, n); the carry out."""
    var carry = UInt64(0)
    for i in range(n):
        var total = UInt128(x.unsafe_offset(i)[]) + UInt128(y.unsafe_offset(i)[]) + UInt128(carry)
        x.unsafe_offset(i)[] = UInt64(total)
        carry = UInt64(total >> 64)
    return carry


@always_inline
def _subtract_limbs[reverse: Bool = False](x: Pointer[mut=True, UInt64, _], y: Pointer[mut=False, UInt64, _], n: Int) -> UInt64:
    """Write x - y (or y - x with reverse) into x and return the borrow."""
    var borrow = UInt64(0)
    for i in range(n):
        var a = UInt128(x.unsafe_offset(i)[])
        var b = UInt128(y.unsafe_offset(i)[])
        var total = (b - a if reverse else a - b) - UInt128(borrow)
        x.unsafe_offset(i)[] = UInt64(total)
        borrow = UInt64(total >> 127)
    return borrow


@always_inline
def _add_limbs(x: MutSpan[UInt64, _], y: ImmSpan[UInt64, _], n: Int) -> UInt64:
    var a = _limb_slice(x, 0, n)
    var b = _limb_slice(y, 0, n)
    return _add_limbs(a.unsafe_ptr(), b.unsafe_ptr(), n)


@always_inline
def _subtract_limbs[reverse: Bool = False](
    x: MutSpan[UInt64, _], y: ImmSpan[UInt64, _], n: Int,
) -> UInt64:
    var a = _limb_slice(x, 0, n)
    var b = _limb_slice(y, 0, n)
    return _subtract_limbs[reverse](a.unsafe_ptr(), b.unsafe_ptr(), n)


@always_inline
def _add_one(x: MutSpan[UInt64, _], value: UInt64) -> UInt64:
    """x += value; the carry out."""
    var carry = value
    for i in range(len(x)):
        if not carry:
            return 0
        var word = x[i] + carry
        carry = UInt64(word < carry)
        x[i] = word
    return carry


@always_inline
def _subtract_one(x: MutSpan[UInt64, _], value: UInt64) -> UInt64:
    """x -= value; the borrow out."""
    var borrow = value
    for i in range(len(x)):
        if not borrow:
            return 0
        var word = x[i]
        x[i] = word - borrow
        borrow = UInt64(word < borrow)
    return borrow


@always_inline
def _multiply_limb_into[add: Bool = False](
    target: MutSpan[UInt64, _], source: ImmSpan[UInt64, _], factor: UInt64,
) -> UInt64:
    """Write source * factor into the target prefix, or add it there.
    Return the carry. The first row never reads the uninitialized target.
    """
    var row = _limb_slice(target, 0, len(source))
    var carry = UInt64(0)
    for i in range(len(source)):
        var total = UInt128(source[i]) * UInt128(factor) + UInt128(carry)
        comptime if add:
            total += UInt128(row[i])
        row[i] = UInt64(total)
        carry = UInt64(total >> 64)
    return carry


@always_inline
def _multiply_rows(a: ImmSpan[UInt64, _], b: ImmSpan[UInt64, _], target: MutSpan[UInt64, _]):
    """Write all len(a) + len(b) limbs, including a zero high limb."""
    debug_assert(len(a) > 0 and len(b) > 0)
    var n = len(a)
    var result = _limb_slice(target, 0, n + len(b))
    result[n] = _multiply_limb_into(result, a, b[0])
    for j in range(1, len(b)):
        result[n + j] = _multiply_limb_into[add=True](_limb_slice(result, j, j + n), a, b[j])


@always_inline
def _product_rows[n: Int](a: Pointer[mut=False, UInt64, _], b: Pointer[mut=False, UInt64, _], r: Pointer[mut=True, UInt64, _]):
    """r[0, 2n) = a[0, n) * b[0, n) for a small fixed n, unrolled: the first
    row writes, the others add."""
    var carry = UInt64(0)
    var factor = UInt128(b.unsafe_offset(0)[])
    comptime for i in range(n):
        var total = UInt128(a.unsafe_offset(i)[]) * factor + UInt128(carry)
        r.unsafe_offset(i)[] = UInt64(total)
        carry = UInt64(total >> 64)
    r.unsafe_offset(n)[] = carry
    comptime for j in range(1, n):
        carry = 0
        factor = UInt128(b.unsafe_offset(j)[])
        comptime for i in range(n):
            var total = UInt128(a.unsafe_offset(i)[]) * factor + UInt128(r.unsafe_offset(i + j)[]) + UInt128(carry)
            r.unsafe_offset(i + j)[] = UInt64(total)
            carry = UInt64(total >> 64)
        r.unsafe_offset(j + n)[] = carry


@always_inline
def _subtract_mul_limbs(
    target: MutSpan[UInt64, _], source: ImmSpan[UInt64, _], factor: UInt64,
) -> UInt64:
    """Subtract source * factor from the target prefix and return the borrow."""
    var row = _limb_slice(target, 0, len(source))
    var borrow = UInt64(0)
    for i in range(len(source)):
        var product = UInt128(source[i]) * UInt128(factor) + UInt128(borrow)
        var low = UInt64(product)
        var limb = row[i]
        row[i] = limb - low
        borrow = UInt64(product >> 64) + UInt64(limb < low)
    return borrow


def _divide_limbs_by_limb(x: MutSpan[UInt64, _], d: UInt64) -> UInt64:
    """Divide x in place by a nonzero d and return the remainder."""
    debug_assert(d != 0)
    if not len(x):
        return 0
    # Each aligned limb supplies exactly two words with the same origin.
    var words = Span(unsafe_ptr=x.unsafe_ptr().unsafe_bitcast[UInt32](), length=2 * len(x))
    return _divide_by_limb_in_place(words, d)


@always_inline
def _used(limbs: Pointer[mut=True, UInt64, _], n: Int) -> Int:
    return _used(Span(unsafe_ptr=limbs, length=n))


@always_inline
def _used(limbs: ImmSpan[UInt64, _]) -> Int:
    return _used(limbs, len(limbs))


@always_inline
def _used(limbs: ImmSpan[UInt64, _], var n: Int) -> Int:
    """Count used limbs in the active prefix without slicing the buffer."""
    debug_assert(0 <= n <= len(limbs))
    while n and not limbs[n - 1]:
        n -= 1
    return n


@always_inline
def _compare(a: ImmSpan[UInt64, _], b: ImmSpan[UInt64, _], n: Int) -> Int:
    var left = _limb_slice(a, 0, n)
    var right = _limb_slice(b, 0, n)
    for i in range(n - 1, -1, -1):
        var x = left[i]
        var y = right[i]
        if x != y:
            return -1 if x < y else 1
    return 0


@always_inline
def _absolute_difference(a: MutSpan[UInt64, _], b: ImmSpan[UInt64, _], n: Int) -> Bool:
    """Replace the first n limbs of a with |a - b| and return whether a < b."""
    if _compare(a, b, n) < 0:
        _ = _subtract_limbs[reverse=True](a, b, n)
        return True
    _ = _subtract_limbs(a, b, n)
    return False


@always_inline
def _compare_used(a: Pointer[mut=False, UInt64, _], an: Int, b: Pointer[mut=False, UInt64, _], bn: Int) -> Int:
    """The sign of a - b for a[0, an) and b[0, bn) without leading zero limbs."""
    if an != bn:
        return -1 if an < bn else 1
    for i in range(an - 1, -1, -1):
        var x = a.unsafe_offset(i)[]
        var y = b.unsafe_offset(i)[]
        if x != y:
            return -1 if x < y else 1
    return 0


@always_inline
def _multiply_by_limb(x: MutSpan[UInt64, _], factor: UInt64) -> UInt64:
    """x *= factor; the carry out."""
    var carry = UInt64(0)
    for i in range(len(x)):
        var total = UInt128(x[i]) * UInt128(factor) + UInt128(carry)
        x[i] = UInt64(total)
        carry = UInt64(total >> 64)
    return carry


@always_inline
def _right_limb(source: ImmSpan[UInt64, _], index: Int, bits: UInt64) -> UInt64:
    """One word of the right shift, reading zeros beyond the source."""
    if index >= len(source):
        return 0
    var word = source[index]
    if bits:
        word >>= bits
        if index + 1 < len(source):
            word |= source[index + 1] << (64 - bits)
    return word


@always_inline
def _shift_right_limbs(source: ImmSpan[UInt64, _], shift: Int, target: MutSpan[UInt64, _]):
    """Write the low len(target) limbs of source >> shift, zero padding as needed."""
    debug_assert(shift >= 0)
    var whole = shift >> 6
    var bits = UInt64(shift & 63)
    for i in range(len(target)):
        target[i] = _right_limb(source, i + whole, bits)


@always_inline
def _shift_right_limbs(x: MutSpan[UInt64, _], shift: Int):
    """Shift in place, reading each word before it can be overwritten."""
    debug_assert(shift >= 0)
    var whole = shift >> 6
    var bits = UInt64(shift & 63)
    for i in range(len(x)):
        x[i] = _right_limb(x, i + whole, bits)


@always_inline
def _shift_left_limbs(x: MutSpan[UInt64, _], n: Int, shift: Int) -> Int:
    """Shift x[:n] in place and return the normalized length.

    A nonempty input needs n + ceil(shift / 64) slots, including any
    zero carry. Traverse high to low so the lower input stays intact.
    """
    debug_assert(0 <= n <= len(x) and shift >= 0)
    if not n:
        return 0
    var whole = shift >> 6
    var bits = UInt64(shift & 63)
    var top = n + whole + Int(bits != 0)
    var output = x[:top]
    if bits:
        output[n + whole] = output[n - 1] >> (64 - bits)
        for i in range(n - 1, 0, -1):
            output[i + whole] = (output[i] << bits) | (output[i - 1] >> (64 - bits))
        output[whole] = output[0] << bits
    elif whole:
        for i in range(n - 1, -1, -1):
            output[i + whole] = output[i]
    if whole:
        output[:whole].fill(0)
    return _used(output)


comptime _BASECASE_LIMBS = 16
"""Up to this many limbs in the shorter operand, a product takes rows of
word multiply-adds on the limbs themselves, unrolled for equal sizes up to 5
limbs: the word kernels' operand scans,
scratch sizing and dispatch cost more than such a product."""


def _multiply_limbs(
    a: Pointer[mut=False, UInt64, _], an: Int, b: Pointer[mut=False, UInt64, _], bn: Int,
    result: Pointer[mut=True, UInt64, _], square: Bool = False,
) raises -> Int:
    """result[0, an + bn) = a[0, an) * b[0, bn) through the word kernels (a
    square, with square, when a and b are one operand); the length without
    leading zero limbs. result must not overlap either operand."""
    if min(an, bn) <= _BASECASE_LIMBS:
        if an == bn and an <= 5:
            if an == 1:
                _product_rows[1](a, b, result)
            elif an == 2:
                _product_rows[2](a, b, result)
            elif an == 3:
                _product_rows[3](a, b, result)
            elif an == 4:
                _product_rows[4](a, b, result)
            else:
                _product_rows[5](a, b, result)
        else:
            _multiply_rows(
                Span(unsafe_ptr=a, length=an), Span(unsafe_ptr=b, length=bn),
                Span(unsafe_ptr=result, length=an + bn),
            )
        return _used(result, an + bn)
    var words = _multiply_with_scratch(
        Span(unsafe_ptr=a.unsafe_bitcast[UInt32](), length=2 * an),
        Span(unsafe_ptr=b.unsafe_bitcast[UInt32](), length=2 * bn),
        Span(unsafe_ptr=result.unsafe_bitcast[UInt32](), length=2 * (an + bn)),
        square,
        _product_scratch_size(2 * an, 2 * bn, square),
    )
    return (words + 1) // 2


@always_inline
def _multiply_full(
    a: ImmSpan[UInt64, _], an: Int, b: ImmSpan[UInt64, _], bn: Int,
    result: MutSpan[UInt64, _], *, square: Bool = False,
) raises -> Int:
    """Multiply active prefixes, allowing leading zero limbs in either input."""
    var left = _limb_slice(a, 0, an)
    var right = _limb_slice(b, 0, bn)
    var output = _limb_slice(result, 0, an + bn)
    return _multiply_limbs(left.unsafe_ptr(), an, right.unsafe_ptr(), bn, output.unsafe_ptr(), square)


@always_inline
def _multiply_limbs(
    a: ImmSpan[UInt64, _], b: ImmSpan[UInt64, _], result: MutSpan[UInt64, _], *, square: Bool = False,
) raises -> Int:
    """Multiply two normalized nonzero magnitudes into a separate buffer."""
    # SAFETY: Even a normalized product can write a zero high limb.
    # Check room for both full lengths before entering the pointer kernel.
    debug_assert(len(a) > 0 and len(b) > 0)
    var output = _limb_slice(result, 0, len(a) + len(b))
    # A normalized product loses at most its top limb. Give the row
    # kernel the same operand twice so it can share cross products.
    if square and len(a) == 2 and len(b) == 2:
        _product_rows[2](a.unsafe_ptr(), a.unsafe_ptr(), output.unsafe_ptr())
        return 3 + Int(output[3] != 0)
    if len(b) == 1:
        var high = _multiply_limb_into(output, a, b[0])
        output[len(a)] = high
        return len(a) + Int(high != 0)
    return _multiply_limbs(a.unsafe_ptr(), len(a), b.unsafe_ptr(), len(b), output.unsafe_ptr(), square)


@always_inline
def _power_bit(
    base: ImmSpan[UInt64, _], current: MutSpan[UInt64, _], target: MutSpan[UInt64, _],
    length: Int, *, first: Bool, multiply: Bool,
) raises -> Int:
    """Square into target. A set bit multiplies back into current."""
    var source = base if first else _limb_slice(current, 0, length).as_imm()
    var used = _multiply_limbs(source, source, target, square=True)
    if multiply:
        return _multiply_limbs(_limb_slice(target, 0, used), base, current)
    return used


def _power_limbs(
    base: ImmSpan[UInt64, _], exponent: Int, result: MutSpan[UInt64, _], other: MutSpan[UInt64, _],
) raises -> Int:
    """Raise a nonzero magnitude to a positive exponent and return its length.

    Both output buffers must hold each full product, including a possible
    zero high limb. The first square reads base and the last write lands
    in result, regardless of the number of multiplications.
    """
    debug_assert(exponent > 0 and len(base) > 0 and base[len(base) - 1] != 0)
    if exponent == 1:
        for i in range(len(base)):
            result[i] = base[i]
        return len(base)
    if exponent == 2:
        return _multiply_limbs(base, base, result, square=True)
    var top = 63 - Int(count_leading_zeros(UInt64(exponent)))
    # One square per lower bit and one extra product per lower set bit.
    var steps = top + Int(pop_count(UInt64(exponent))) - 1
    var into_result = steps & 1 != 0
    var length = len(base)
    for bit in range(top - 1, -1, -1):
        var multiply = (exponent >> bit) & 1 != 0
        if into_result:
            length = _power_bit(base, other, result, length, first=bit == top - 1, multiply=multiply)
        else:
            length = _power_bit(base, result, other, length, first=bit == top - 1, multiply=multiply)
        if not multiply:
            into_result = not into_result
    return length


# Let callers discard unused result views and their slice checks.
@always_inline
def _divide_normalized[o: MutOrigin](
    block: MutSpan[UInt64, o], scratch_start: Int, numerator: ContiguousSlice, denominator: ContiguousSlice,
) -> Tuple[ImmSpan[UInt64, ImmOrigin(o)], ImmSpan[UInt64, ImmOrigin(o)], UInt64]:
    """Return the quotient, shifted remainder and shift, borrowing block.

    Both inputs lie in the prefix before scratch_start. The divisor has a
    nonzero top limb. The suffix needs 2 * (len(num) + 1) limbs for the
    normalized dividend followed by the divisor and quotient.
    """
    var inputs = block[:scratch_start].as_imm()
    var num = inputs[numerator]
    var den = inputs[denominator]
    var nn = len(num)
    var dn = len(den)
    debug_assert(0 < dn <= nn and den[dn - 1] != 0)
    debug_assert(len(block) - scratch_start >= 2 * (nn + 1))
    var norm = UInt64(count_leading_zeros(den[dn - 1]))
    var size = nn + 1
    var work = block[scratch_start:scratch_start + 2 * size]
    comptime for part in range(2):
        var source = num if part == 0 else den
        var target = work[:nn] if part == 0 else work[size:size + dn]
        var carry = UInt64(0)
        for i in range(len(source)):
            var limb = source[i]
            target[i] = (limb << norm) | carry
            carry = limb >> (64 - norm) if norm else 0
        comptime if part == 0:
            # Carry < 2**norm <= 2**63, strictly below the normalized
            # divisor's top limb. No additional zero limb is needed.
            work[nn] = carry
    _divide_ranges[packed=True](work, dn)
    return (work[size + dn:].as_imm(), work[:dn].as_imm(), norm)
