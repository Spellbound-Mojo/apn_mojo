"""Exact references and storage, rounding and scheduling contracts for statistics."""

from std.testing import TestSuite, assert_equal, assert_true, assert_raises
from apn_mojo import (
    batch, Batch, SparseBatch, Integer, Rational, Float, FloatFormat, Complex, ComplexContext,
    ArithmeticContext, RoundingMode, ldexp, mean, variance, mean_variance, sqrt, stddev, rms, norm,
    dot, get_num_threads, set_num_threads,
)


def test_exact_families_and_degrees_of_freedom() raises:
    var x = Batch[Integer]([1, 2, 3, 4])
    var m, v = mean_variance(x)
    comptime assert type_of(m) == Rational and type_of(v) == Rational
    assert_equal(m, Rational(5, 2))
    assert_equal(v, Rational(5, 4))
    assert_equal(variance(x, ddof=1), Rational(5, 3))
    assert_equal(batch.variance(x, ddof=3), Rational(5))
    assert_equal(mean(x), m)
    var y = Batch[Rational]([Rational(1, 3), Rational(2, 3), Rational(4, 3)])
    var a, b = batch.mean_variance(y, ddof=1)
    assert_equal(batch.mean(y), Rational(7, 9))
    assert_equal(a, mean(y))
    assert_equal(b, Rational(7, 27))
    assert_equal(variance(y), Rational(14, 81))
    var huge = Integer(1) << 2048
    assert_equal(variance(Batch[Integer]([huge, huge + 1, huge + 2])), Rational(2, 3))


def test_integer_moments_keep_small_variance_after_wide_squares() raises:
    var lo = Integer(Int64.min)
    var u = Integer(UInt64.max)
    var x = Batch[Integer]([lo, u, lo, u, lo + 1, u - 1, lo + 1, u - 1], shape=[4, 2])
    var m, v = mean_variance(x.transpose(), axis=1, ddof=1)
    assert_equal(m.to_list(), [Rational(lo * 2 + 1, 2), Rational(u * 2 - 1, 2)])
    assert_equal(v.to_list(), [Rational(1, 3), Rational(1, 3)])
    assert_equal(variance(x, axis=0).to_list(), [Rational(1, 4), Rational(1, 4)])
    var c = ArithmeticContext(format=FloatFormat(97))
    var constant = Batch[Integer]([lo, lo, lo, lo])
    assert_equal(norm(constant, context=c), Float(-lo * 2, context=c))
    assert_equal(rms(constant, context=c), Float(-lo, context=c))


def test_integer_moments_combine_large_sparse_fill_multiplicities() raises:
    var n = Int.max
    var fill = Integer(Int64.min)
    var x = SparseBatch[Integer](
        shape=[n], fill=fill, indices=[7, n - 3], values=[fill - 1, fill + 1],
    )
    var m, v = mean_variance(x, ddof=1)
    assert_equal(m, Rational(fill))
    assert_equal(v, Rational(2, n - 1))
    assert_equal(mean(x), m)
    assert_equal(variance(x), Rational(2, n))


def test_strided_and_multiaxis_results() raises:
    var a = Batch[Integer]([1, 2, 3, 4, 5, 6, 7, 8], shape=[2, 2, 2])
    var x = a.transpose([2, 0, 1])
    var m, v = mean_variance(x, axis=[-1, 0], keepdims=True, ddof=1)
    comptime assert type_of(m) == Batch[Rational] and type_of(v) == Batch[Rational]
    assert_equal(m.shape(), [1, 2, 1])
    assert_equal(v.shape(), m.shape())
    assert_equal(m.to_list(), [Rational(5, 2), Rational(13, 2)])
    assert_equal(v.to_list(), [Rational(5, 3), Rational(5, 3)])
    assert_equal(mean(x, axis=[0, 2]).to_list(), m.to_list())
    assert_equal(variance(x, axis=[0, 2], ddof=1).to_list(), v.to_list())
    var identity, zeros = mean_variance(x, axis=[])
    assert_equal(identity.shape(), x.shape())
    for i in range(len(x)):
        assert_equal(identity[i], Rational(x[i]))
        assert_equal(zeros[i], Rational(0))
    assert_equal(variance(x, axis=[2, 1, 0]).item(), variance(x))
    assert_equal(mean(a[a > 4]), Rational(13, 2))
    assert_equal(mean(a[::-2]), Rational(5))


def test_empty_lanes_and_invalid_requests() raises:
    var empty = Batch[Integer]()
    with assert_raises(contains="empty"):
        _ = mean(empty)
    var x = SparseBatch[Float](shape=[2, 0, 3], fill=Float(2))
    with assert_raises(contains="empty"):
        _ = variance(x)
    with assert_raises(contains="empty"):
        _ = mean_variance(x, axis=1)
    var a, b = mean_variance(x, axis=[0, 2], keepdims=True)
    assert_equal(a.shape(), [1, 0, 1])
    assert_equal(b.size(), 0)
    assert_equal(mean(x.to_dense(), axis=0).shape(), [0, 3])
    var y = Batch[Integer]([1, 2, 3, 4], shape=[2, 2])
    with assert_raises(contains="ddof"):
        _ = variance(y, ddof=-1)
    with assert_raises(contains="ddof"):
        _ = mean_variance(y, axis=-1, ddof=2)
    with assert_raises(contains="ddof"):
        _ = variance(y, ddof=5)
    with assert_raises(contains="twice"):
        _ = mean(y, axis=[0, -2])
    with assert_raises():
        _ = variance(y, axis=2)
    with assert_raises(contains="exact"):
        _ = mean(y, context=ArithmeticContext())
    var scalar = SparseBatch[Integer](shape=[], fill=8)
    assert_equal(mean(scalar), Rational(8))
    assert_equal(variance(scalar), Rational(0))


def test_sparse_fields_prune_independently() raises:
    # Row 0 has the fill mean but positive variance. Row 2 is constant
    # with a different mean. Row 1 supplies the implicit lane.
    var x = SparseBatch[Integer](shape=[3, 2], fill=3, indices=[0, 1, 4, 5], values=[2, 4, 5, 5])
    var m, v = mean_variance(x, axis=-1)
    comptime assert type_of(m) == SparseBatch[Rational] and type_of(v) == SparseBatch[Rational]
    assert_equal(m.indices(), [2])
    assert_equal(v.indices(), [0])
    assert_equal(m.fill_value().value(), Rational(3))
    assert_equal(v.fill_value().value(), Rational(0))
    assert_equal(m[2], Rational(5))
    assert_equal(v[0], Rational(1))
    var y = x.transpose()
    assert_equal(batch.mean(y, axis=0).to_dense().to_list(), m.to_dense().to_list())
    assert_equal(batch.variance(y, axis=0).to_dense().to_list(), v.to_dense().to_list())
    var full = SparseBatch[Float](shape=[2], fill=Float.nan(), indices=[0, 1], values=[Float(0), Float(2)])
    assert_equal(variance(full), Float(1))


def test_sparse_extents_and_exact_multiplicities() raises:
    var n = 1_000_000_000_000
    var x = SparseBatch[Rational](shape=[n], fill=Rational(1, 3), indices=[7], values=[Rational(4, 3)])
    var m, v = mean_variance(x, ddof=1)
    assert_equal(m, Rational(1, 3) + Rational(1, n))
    assert_equal(v, Rational(1, n))
    var y = SparseBatch[Float](shape=[n], fill=Float(2), indices=[0], values=[Float(3)])
    var f, g = mean_variance(y)
    assert_true(f.same_representation(Float(Rational(2) + Rational(1, n))))
    assert_true(g.same_representation(Float(Rational(Integer(n - 1), Integer(n) * n))))
    var huge = SparseBatch[Integer](shape=[Int.max], fill=5, indices=[1], values=[6])
    assert_equal(variance(huge, ddof=1), Rational(1, Int.max))
    var grid = SparseBatch[Float](shape=[n, 4], fill=Float(7), indices=[9], values=[Float(3)])
    var p, q = mean_variance(grid, axis=1)
    assert_equal(p.indices(), [2])
    assert_equal(q.indices(), [2])
    assert_equal(p[2], Float(6))
    assert_equal(q[2], Float(3))


def _check_exact_deviations(data: List[Float]) raises:
    var total = Rational()
    var squares = Rational()
    for value in data:
        var exact = value.to_rational_exact()
        total = total + exact
        squares = squares + exact * exact
    var average = total / Rational(len(data))
    var ss = Rational()
    for value in data:
        var delta = value.to_rational_exact() - average
        ss = ss + delta * delta
    var x = Batch[Float](data)
    for mode in [RoundingMode.nearest_even, RoundingMode.toward_zero, RoundingMode.toward_positive,
                 RoundingMode.toward_negative, RoundingMode.away_from_zero]:
        for p in [2, 11, 53, 321]:
            var c = ArithmeticContext(format=FloatFormat(p), rounding=mode)
            assert_true(norm(x, context=c).same_representation(sqrt(squares, context=c)))
            assert_true(rms(x, context=c).same_representation(sqrt(squares / Rational(len(data)), context=c)))
            for ddof in [0, 1, 5]:
                var exact = ss / Rational(len(data) - ddof)
                assert_true(stddev(x, context=c, ddof=ddof).same_representation(sqrt(exact, context=c)))
                var m, v = mean_variance(x, context=c, ddof=ddof)
                assert_true(m.same_representation(Float(average, context=c)))
                assert_true(v.same_representation(Float(ss / Rational(len(data) - ddof), context=c)))
                assert_true(m.same_representation(mean(x[::-1], context=c)))
                assert_true(v.same_representation(variance(x, context=c, ddof=ddof)))


def test_float_rounding_against_exact_deviations() raises:
    var source = ArithmeticContext(format=FloatFormat(320))
    var offset = Integer(1) << 240
    var data = List[Float]()
    for k in [-3, 0, 1, 2, 4, 7, -5]:
        data.append(Float(offset + k, context=source))
    _check_exact_deviations(data)
    var equal = Batch[Float]([Float(offset), Float(offset)])
    var tight = ArithmeticContext(format=FloatFormat.binary64(), trap_overflow=True)
    # The unscaled total exceeds binary64. Both outputs still fit.
    var high = ldexp(Float(1), 1023)
    assert_equal(mean(Batch[Float]([high, high]), context=tight), high)
    assert_true(variance(Batch[Float]([high, high]), context=tight).is_zero())
    assert_true(variance(equal).is_zero())


def test_mixed_scales_against_exact_deviations() raises:
    # The sum contains isolated groups of words and a long borrow. Its
    # square exercises products both within and between the groups.
    var source = ArithmeticContext(format=FloatFormat(256))
    var data = List[Float]()
    var coefficient = (Integer(1) << 231) + (Integer(1) << 117) + 31
    for scale in [-1400, -975, -511, -127, 160, 300, 704]:
        var x = Float(coefficient + scale, context=source)
        data.append(ldexp(-x if scale < 0 else x, scale))
    _check_exact_deviations(data)


def test_exponent_gaps_and_rounding_boundaries() raises:
    # Squaring the exact sum with a long borrow must leave the gap compressed.
    var gap = Int(1) << 40
    var tiny = ldexp(Float(1), -gap)
    var up = ArithmeticContext(rounding=RoundingMode.toward_positive)
    var down = ArithmeticContext(rounding=RoundingMode.toward_negative)
    var quarter = Float(Rational(1, 4))
    var a = Batch[Float]([Float(1), -tiny])
    var b = Batch[Float]([Float(1), tiny])
    assert_true(variance(a, context=up) > quarter and variance(a, context=down) == quarter)
    assert_true(variance(b, context=down) < quarter and variance(b, context=up) == quarter)
    var high = ldexp(Float(1), gap)
    var x = Batch[Float]([high, -high, Float(1)])
    assert_equal(mean(x), Float(Rational(1, 3)))
    var low = ArithmeticContext(format=FloatFormat.binary64(), trap_underflow=True)
    with assert_raises():
        _ = variance(Batch[Float]([tiny, -tiny]), context=low)


def test_traps_nonfinite_and_signed_zero() raises:
    var trap = ArithmeticContext(format=FloatFormat(1), trap_inexact=True)
    var x = Batch[Float]([Float(1), Float(2)])
    assert_equal(variance(x, context=trap), Float(Rational(1, 4)))
    with assert_raises():
        _ = mean_variance(x, context=trap)
    with assert_raises():
        _ = mean(x, context=trap)
    var y = Batch[Float]([Float.zero(negative=True), Float.zero(negative=True)])
    assert_true(mean(y).signbit() and not variance(y).signbit())
    var inf = Batch[Float]([Float.infinity(), Float(1)])
    assert_true(mean(inf).is_infinite() and variance(inf).is_nan())
    var invalid = ArithmeticContext(trap_invalid=True)
    with assert_raises():
        _ = variance(inf, context=invalid)
    var nan = Batch[Float]([Float.nan(), Float(1)])
    var m, v = mean_variance(nan, context=invalid)
    assert_true(m.is_nan() and v.is_nan())
    var mixed = Batch[Float]([Float(1, context=trap), Float(1, context=ArithmeticContext(format=FloatFormat.binary64()))])
    with assert_raises():
        _ = mean(mixed)
    assert_equal(mean(mixed, context=trap), Float(1))


def test_complex_squared_modulus_and_component_formats() raises:
    var x = Batch[Complex]([Complex(1, 2), Complex(3, 6)])
    var m, v = mean_variance(x)
    comptime assert type_of(m) == Complex and type_of(v) == Float
    assert_equal(m, Complex(2, 4))
    assert_equal(v, Float(5))
    assert_equal(variance(x, ddof=1), Float(10))
    var c = ComplexContext(real=ArithmeticContext(format=FloatFormat(17)), imag=ArithmeticContext(format=FloatFormat(43)))
    var z = SparseBatch[Complex](shape=[3, 2], fill=Complex(1, 2), indices=[1], values=[Complex(3, 6)])
    var a, b = batch.mean_variance(z, axis=1, context=c)
    comptime assert type_of(a) == SparseBatch[Complex] and type_of(b) == SparseBatch[Float]
    assert_equal(a[0].real().precision(), 17)
    assert_equal(a[0].imag().precision(), 43)
    assert_equal(b[0].precision(), 17)
    assert_equal(b[0], Float(5))
    assert_equal(a.indices(), [0])
    assert_equal(b.indices(), [0])
    assert_true(a[0].same_representation(mean(x, context=c)))
    assert_true(b[0].same_representation(variance(x, context=c)))


def test_chunk_merging_and_thread_counts() raises:
    var values = List[Float]()
    var integers = List[Integer]()
    var fractions = List[Rational]()
    var complex_values = List[Complex]()
    var slots = List[Int]()
    var exceptions = List[Float]()
    for i in range(16384):
        var k = 1 + (i % 2) * 4
        var x = Float(k)
        values.append(x)
        integers.append(Integer(k))
        fractions.append(Rational(k, 3))
        complex_values.append(Complex(k, -2 * k))
        if i % 2:
            slots.append(i)
            exceptions.append(x)
    var dense = Batch[Float](values)
    var whole = Batch[Integer](integers^)
    # Almost equal values force repeated conversions of square sums in
    # every chunk. The variance is still exactly four.
    var lo = Integer(Int64.min)
    var shifted = Batch[Integer]([lo + (i % 2) * 4 for i in range(16384)])
    var ratios = Batch[Rational](fractions^)
    var points = Batch[Complex](complex_values^)
    var sparse = SparseBatch[Float](shape=[len(values)], fill=Float(1), indices=slots, values=exceptions)
    var old = get_num_threads()
    try:
        for workers in [1, 4]:
            set_num_threads(workers)
            var a, b = mean_variance(dense)
            var c, d = mean_variance(sparse)
            assert_equal(a, Float(3))
            assert_equal(b, Float(4))
            assert_true(a.same_representation(c) and b.same_representation(d))
            var m, v = mean_variance(dense.reshape([128, 128]), axis=1, ddof=1)
            assert_equal(m[2], Float(3))
            assert_equal(v[60], Float(Rational(512, 127)))
            assert_equal(stddev(dense), Float(2))
            assert_equal(rms(sparse), sqrt(Float(13)))
            assert_equal(norm(dense), sqrt(Float(13 * len(dense))))
            assert_equal(stddev(points), sqrt(Float(20)))
            assert_equal(rms(points), sqrt(Float(65)))
            assert_equal(norm(points), sqrt(Float(65 * len(points))))
            var im, iv = mean_variance(whole)
            assert_equal(im, Rational(3))
            assert_equal(iv, Rational(4))
            var sm, sv = mean_variance(shifted)
            assert_equal(sm, Rational(lo + 2))
            assert_equal(sv, iv)
            assert_equal(dot(shifted, shifted[::-1]), lo * (lo + 4) * len(shifted))
            var rm, rv = mean_variance(ratios)
            assert_equal(rm, Rational(1))
            assert_equal(rv, Rational(4, 9))
            var zm, zv = mean_variance(points)
            assert_equal(zm, Complex(3, -6))
            assert_equal(zv, Float(20))
    finally:
        set_num_threads(old)


def test_exact_roots_require_output_precision() raises:
    var a = Batch[Integer]([-3, 4])
    var c = ArithmeticContext(format=FloatFormat(97))
    with assert_raises(contains="ArithmeticContext"):
        _ = norm(a)
    with assert_raises(contains="ArithmeticContext"):
        _ = stddev(a, axis=0)
    var b = SparseBatch[Rational](shape=[2], fill=Rational(-3, 7), indices=[1], values=[Rational(4, 7)])
    with assert_raises(contains="ArithmeticContext"):
        _ = rms(b)
    assert_equal(batch.norm(a, context=c), Float(5))
    assert_true(stddev(a, context=c).same_representation(Float(Rational(7, 2), context=c)))
    assert_equal(rms(a, context=c), sqrt(Rational(25, 2), context=c))
    assert_equal(norm(b, context=c), Float(Rational(5, 7), context=c))
    assert_equal(batch.stddev(b, ddof=1, context=c), sqrt(Rational(1, 2), context=c))
    assert_equal(batch.rms(b, context=c), sqrt(Rational(25, 98), context=c))
    var large = Integer(1) << 1024
    var integers = Batch[Integer]([large + 3, large + 5, large + 7])
    assert_equal(stddev(integers, ddof=1, context=c), Float(2))


def test_rounded_root_is_not_root_of_rounded_variance() raises:
    # Exact variance 13/8 rounds to 3/2 at two bits. Their square roots
    # straddle 5/4, the midpoint between 1 and 3/2.
    var c = ArithmeticContext(format=FloatFormat(2))
    var a = Float(Rational(3, 2))
    var v = Batch[Float]([Float(-1), Float(1), -a, a])
    assert_equal(sqrt(variance(v, context=c), context=c), Float(1))
    assert_equal(stddev(v, context=c), a)
    assert_equal(rms(v, context=c), a)
    var w = Batch[Float]([Float(1), Float(Rational(3, 4)), Float(Rational(1, 4))])
    assert_equal(norm(w, context=c), a)
    # The intermediate square is inexact, but its root is exact.
    var trap = ArithmeticContext(format=FloatFormat(2), trap_inexact=True)
    var pair = Batch[Float]([-a, a])
    with assert_raises():
        _ = variance(pair, context=trap)
    assert_equal(stddev(pair, context=trap), a)
    assert_equal(rms(pair, context=trap), a)
    assert_equal(norm(pair[:1], context=trap), a)
    with assert_raises():
        _ = norm(pair, context=trap)


def test_root_range_and_compressed_ties() raises:
    var tight = ArithmeticContext(format=FloatFormat.binary64(), trap_overflow=True, trap_underflow=True)
    for exponent in [-1022, 1023]:
        var x = ldexp(Float(1), exponent)
        var data = Batch[Float]([x, -x])
        assert_equal(stddev(data, context=tight), x)
        assert_equal(rms(data, context=tight), x)
        assert_equal(norm(data[:1], context=tight), x)
    var tiny = ldexp(Float(1), -(Int(1) << 40))
    var c = ArithmeticContext(format=FloatFormat(2))
    var three_halves = Float(Rational(3, 2))
    var tie = Batch[Float]([Float(1), Float(Rational(3, 4)), tiny])
    assert_equal(norm(tie[:2], context=c), Float(1))
    assert_equal(norm(tie, context=c), three_halves)
    var y = Float(Rational(5, 2))
    assert_equal(stddev(Batch[Float]([y, tiny]), context=c), Float(1))
    assert_equal(stddev(Batch[Float]([y, -tiny]), context=c), three_halves)
    # The smallest positive output is 1. The half-way value rounds down.
    var low = ArithmeticContext(format=FloatFormat(2, emin=1, emax=1))
    assert_true(stddev(Batch[Float]([Float(1), tiny]), context=low).is_zero())
    assert_equal(stddev(Batch[Float]([Float(1), -tiny]), context=low), Float(1))
    var at = Batch[Float]([Float(1), Float(0), Float(0), Float(0)])
    assert_true(rms(at, context=low).is_zero())
    assert_equal(rms(Batch[Float]([Float(1), Float(0), Float(0), tiny]), context=low), Float(1))


def test_root_empty_lanes_ddof_and_special_values() raises:
    var c = ArithmeticContext(format=FloatFormat(31))
    var x = SparseBatch[Float](shape=[2, 0, 3], fill=Float(5))
    assert_true(norm(x).is_zero())
    var zeros = norm(x, axis=1, keepdims=True, context=c)
    assert_equal(zeros.shape(), [2, 1, 3])
    assert_equal(zeros.indices(), List[Int]())
    assert_true(zeros[0].is_zero() and zeros[0].precision() == 31)
    assert_true(norm(Batch[Complex]()).is_zero())
    assert_true(norm(Batch[Integer](), context=c).is_zero())
    with assert_raises(contains="empty"):
        _ = stddev(x)
    with assert_raises(contains="empty"):
        _ = rms(x, axis=1)
    assert_equal(rms(x, axis=0).shape(), [0, 3])
    var a = Batch[Float]([Float.zero(negative=True)])
    with assert_raises(contains="ddof"):
        _ = stddev(a, ddof=-1)
    with assert_raises(contains="ddof"):
        _ = stddev(a, ddof=1)
    assert_true(not norm(a).signbit() and not rms(a).signbit() and not stddev(a).signbit())
    var invalid = ArithmeticContext(trap_invalid=True)
    var both = Batch[Float]([Float.infinity(negative=True), Float.nan()])
    assert_true(norm(both, context=invalid).is_infinite() and not norm(both).signbit())
    assert_true(rms(both, context=invalid).is_infinite())
    assert_true(stddev(both).is_nan())
    with assert_raises():
        _ = stddev(both, context=invalid)
    var nan = both[1:]
    assert_true(rms(nan).is_nan() and norm(nan).is_nan() and stddev(nan).is_nan())


def test_root_complex_axes_and_sparse_fills() raises:
    var c = ComplexContext(real=ArithmeticContext(format=FloatFormat(17)), imag=ArithmeticContext(format=FloatFormat(41)))
    var x = SparseBatch[Complex](shape=[3, 2], fill=Complex(3, 4), indices=[1], values=[Complex(-3, -4)])
    var s = stddev(x, axis=-1, keepdims=True, context=c)
    var r = rms(x, axis=-1, context=c)
    var n = norm(x, axis=-1, context=c)
    comptime assert type_of(s) == SparseBatch[Float]
    assert_equal(s.indices(), [0])
    assert_equal(s.shape(), [3, 1])
    assert_equal(s[0], Float(5))
    assert_equal(s[0].precision(), 17)
    assert_true(s[1].is_zero())
    assert_true(len(r.indices()) == 0 and len(n.indices()) == 0)
    assert_equal(r[0], Float(5))
    assert_equal(n[0], sqrt(Integer(50), context=c.real()))
    var y = x.to_dense().transpose()
    assert_equal(norm(y, axis=[0, 1]).item(), sqrt(Integer(150), context=ArithmeticContext()))
    assert_equal(stddev(y, axis=0, context=c).to_list(), s.to_dense().to_list())
    assert_equal(rms(y, axis=[], context=c).shape(), y.shape())
    assert_equal(norm(y, axis=[])[1], Float(5))
    var z = Batch[Complex]([Complex(1, 2), Complex(3, 6)])
    assert_equal(stddev(z, ddof=1), sqrt(Float(10)))
    assert_equal(norm(z), sqrt(Float(50)))
    assert_equal(rms(z), Float(5))


def test_root_trillion_element_runs_and_wide_denominator() raises:
    var n = Int.max
    var x = SparseBatch[Float](shape=[n], fill=Float(2), indices=[0], values=[Float(3)])
    var c = ArithmeticContext(format=FloatFormat(173))
    var q = Integer(n) * 4 + 5
    assert_true(norm(x, context=c).same_representation(sqrt(q, context=c)))
    assert_true(rms(x, context=c).same_representation(sqrt(Rational(q, Integer(n)), context=c)))
    assert_true(stddev(x, ddof=1, context=c).same_representation(sqrt(Rational(1, n), context=c)))
    var grid = SparseBatch[Integer](shape=[1_000_000_000_000, 2], fill=3, indices=[3], values=[4])
    var a = norm(grid, axis=1, context=c)
    assert_equal(a.indices(), [1])
    assert_equal(a[1], Float(5))
    assert_equal(a[0], sqrt(Integer(18), context=c))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
