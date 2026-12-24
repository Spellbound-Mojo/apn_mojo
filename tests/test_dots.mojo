"""Round-once dot products across native, wide and sparse exponent ranges."""

from std.testing import TestSuite, assert_equal, assert_raises, assert_true
from apn_mojo import (
    ArithmeticContext, Batch, Complex, ComplexContext, Float, FloatFormat, Integer, Rational,
    RoundingMode, dot, get_num_threads, ldexp, set_num_threads, vdot,
)


def _context(bits: Int) raises -> ArithmeticContext:
    return ArithmeticContext(format=FloatFormat(bits))


def test_all_ones_significands_keep_every_product_bit() raises:
    # A 60-bit pair fits the partial across a 64-element chunk. Higher
    # precisions exercise the 128-bit, 256-bit and general product paths.
    for p in [24, 53, 59, 60, 61, 63, 64, 65, 127, 128, 129, 257]:
        var m = (Integer(1) << p) - 1
        var x = Float(m, context=_context(p))
        var exact = _context(2 * p + 9)
        for n in [1, 63, 64, 65, 127, 128, 129]:
            var a = Batch[Float](List[Float](length=n, fill=x))
            var b = Batch[Float](List[Float](length=n, fill=-x))
            assert_equal(dot(a, b, context=exact), Float(-(m * m * n), context=exact))


def test_cancellation_keeps_low_bits_and_sparse_outliers() raises:
    var c = _context(53)
    var one = Float(1, context=c)
    var eps = ldexp(one, -52)
    var a = Batch[Float]([one + eps, -one])
    var b = Batch[Float]([one - eps, one])
    # Rounding either product first would lose this residual.
    assert_equal(dot(a, b), -ldexp(one, -104))
    var gap = Int(1) << 40
    var large = ldexp(one, gap)
    var tiny = ldexp(one, -gap)
    var x = Batch[Float]([one, large, tiny, -large, -one])
    var y = Batch[Float](List[Float](length=5, fill=one))
    assert_equal(dot(x, y), tiny)
    assert_equal(dot(x[::-1], y), tiny)
    var down = ArithmeticContext(format=FloatFormat(53), rounding=RoundingMode.toward_negative)
    var up = ArithmeticContext(format=FloatFormat(53), rounding=RoundingMode.toward_positive)
    var just_over = Batch[Float]([one, tiny])
    assert_equal(dot(just_over, y[:2], context=down), one)
    assert_equal(dot(just_over, y[:2], context=up), one + eps)


def test_complex_streams_round_once_in_each_component() raises:
    var p = _context(53)
    var m = (Integer(1) << 52) + 1
    var x = Float(m, context=p)
    var y = Float(m - 1, context=p)
    var z = Batch[Complex]([Complex(x, y)])
    var real = m * m - (m - 1) * (m - 1)
    var imag = 2 * m * (m - 1)
    var length2 = m * m + (m - 1) * (m - 1)
    for mode in [RoundingMode.nearest_even, RoundingMode.toward_zero, RoundingMode.toward_positive,
                 RoundingMode.toward_negative, RoundingMode.away_from_zero]:
        var rc = ArithmeticContext(format=FloatFormat(17), rounding=mode)
        var ic = ArithmeticContext(format=FloatFormat(39), rounding=mode)
        var c = ComplexContext(real=rc, imag=ic)
        assert_equal(dot(z, z, context=c).to_json(), Complex(real, imag, context=c).to_json())
        var norm2 = vdot(z, z, context=c)
        assert_equal(norm2.real(), Float(length2, context=rc))
        assert_true(norm2.imag().is_zero())
        assert_equal(norm2.imag().signbit(), mode == RoundingMode.toward_negative)


def test_complex_format_selection_and_mixed_conjugation() raises:
    var z = Batch[Complex]([Complex(Float(3, context=_context(53)), Float(4, context=_context(24)))])
    var w = Batch[Complex]([Complex(Float(5, context=_context(19)), Float(-2, context=_context(37)))])
    var result = dot(z, w)
    assert_equal(result.real_format(), FloatFormat(53))
    assert_equal(result.imag_format(), FloatFormat(37))
    assert_equal(result, Complex(23, 14))
    assert_equal(vdot(z, w), Complex(7, -26))
    var r = Batch[Rational]([Rational(2, 3)])
    var c = _context(29)
    assert_equal(vdot(z, r, context=c), Complex(2, Rational(-8, 3), context=c))
    assert_equal(vdot(r, z, context=c), Complex(2, Rational(8, 3), context=c))
    var f = Batch[Float]([Float(2, context=c)])
    assert_equal(vdot(z, f), Complex(6, -8))
    assert_equal(dot(f, z), Complex(6, 8))
    var incompatible = Batch[Complex]([Complex(2, 3, context=ArithmeticContext(format=FloatFormat.binary64()))])
    with assert_raises(contains="FormatMismatch"):
        _ = dot(z, incompatible)
    assert_equal(dot(z, incompatible, context=c), Complex(-6, 17))


def test_special_values_signs_and_traps_precede_rounding() raises:
    var inf = Float.infinity()
    var zeros = Batch[Float]([Float.zero(negative=True)])
    var one = Batch[Float]([Float(1)])
    assert_true(dot(zeros, one).signbit())
    var invalid = ArithmeticContext(trap_invalid=True)
    with assert_raises():
        _ = dot(zeros, Batch[Float]([inf]), context=invalid)
    var z = Batch[Complex]([Complex(1, inf)])
    var w = Batch[Complex]([Complex(-2, 3)])
    assert_equal(dot(z, w), Complex(-inf, -inf))
    assert_equal(vdot(z, w), Complex(inf, inf))
    assert_true(dot(Batch[Complex]([Complex(Float.nan(), 1)]), w).real().is_nan())
    var c = ArithmeticContext(format=FloatFormat(3), trap_inexact=True)
    with assert_raises(contains="imaginary component"):
        _ = dot(Batch[Complex]([Complex(0, 3)]), Batch[Complex]([Complex(3, 0)]), context=c)
    var high = Batch[Float]([ldexp(Float(1), 600)])
    with assert_raises():
        _ = dot(high, high, context=ArithmeticContext(format=FloatFormat.binary64(), trap_overflow=True))


def test_reversed_chunks_agree_across_workers() raises:
    var n = 16385
    var c = _context(53)
    var x = Float((Integer(1) << 52) + 1, context=c)
    var y = Float(1, context=c)
    var z = Batch[Complex]([Complex(x if i % 2 == 0 else -x, y) for i in range(n)])
    var ones = Batch[Complex](List[Complex](length=n, fill=Complex(y, y)))
    var m = (Integer(1) << 52) + 1
    var old = get_num_threads()
    try:
        for threads in [1, 4]:
            set_num_threads(threads)
            assert_equal(dot(z[::-1], ones), Complex(m - n, m + n))
            assert_equal(vdot(z[::-1], ones), Complex(m + n, m - n))
    finally:
        set_num_threads(old)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
