"""Independent oracles for first errors and empty container formats."""

from std.testing import TestSuite, assert_equal, assert_raises, assert_true
from apn_mojo import (
    ArithmeticContext, Batch, Complex, Float, FloatFormat, SparseBatch, SparseMask,
    Integer, RoundingMode, add, get_num_threads, set_num_threads, sum, sum_sequential, sum_tree,
)


def test_first_conflict_across_chunk_boundaries() raises:
    var c = ArithmeticContext(format=FloatFormat(24, emin=-40, emax=40))
    var a = Float(1)
    var b = Float(1, context=c)
    var old = get_num_threads()
    try:
        for workers in [1, 4]:
            set_num_threads(workers)
            for n in [127, 128, 129, 192, 256]:
                # At length 129 the driver creates three chunks of length 43.
                var k = 43 if n == 129 else 128 if n == 192 else 64
                var x = SparseBatch[Float](shape=[n], fill=a, indices=[k], values=[b])
                var message = String("Float sum element ", k, ":")
                with assert_raises(contains=message):
                    _ = sum(x)
                with assert_raises(contains=message):
                    _ = sum(x.to_dense())
                assert_equal(sum(x, context=c), Float(n))
    finally:
        set_num_threads(old)


def test_earlier_lane_and_complex_component_take_precedence() raises:
    var c = ArithmeticContext(format=FloatFormat(24, emin=-40, emax=40))
    var a = Float(1)
    var b = Float(1, context=c)
    var indices = List[Int]()
    var values = List[Float]()
    var z = List[Complex]()
    for i in range(64, 128):
        indices.append(i)
        values.append(b)
        z.append(Complex(b, b))
    var y = SparseBatch[Complex](shape=[128], fill=Complex(a, a), indices=indices, values=z)
    with assert_raises(contains="real component: Float sum element 64:"):
        _ = sum(y)
    with assert_raises(contains="real component: Float sum element 64:"):
        _ = sum(y.to_dense())
    indices.append(131)
    values.append(b)
    var x = SparseBatch[Float](shape=[2, 128], fill=a, indices=indices, values=values)
    with assert_raises(contains="Float sum element 64:"):
        _ = sum(x, axis=1)
    with assert_raises(contains="Float sum element 64:"):
        _ = sum(x.to_dense(), axis=1)


def test_empty_float_formats_follow_container_through_views() raises:
    var c = ArithmeticContext(format=FloatFormat(24, emin=-40, emax=40))
    var b = Float(1, context=c)
    var d = Batch[Float](b).reshape([1])
    # Conversions must preserve defaults even when all values or none are stored.
    for fill in [b, Float.infinity()]:
        var x = SparseBatch[Float].from_dense(d, fill=fill)
        var empty = x.reshape([1, 1]).transpose().at(0, 0)[:0]
        assert_equal(sum(empty).format(), c.format())
        assert_equal(sum_tree(empty).format(), c.format())
        assert_equal(sum_sequential(empty).format(), c.format())
        assert_equal(sum(empty.to_dense()).format(), c.format())
        assert_equal(sum(x.to_dense()[:0]).format(), c.format())
        assert_equal(sum(x[SparseMask(shape=[1], fill=False)]).format(), c.format())
        var rows = x.broadcast_to([2, 1], max_stored=2).slice(1, 0, 0)
        assert_equal(sum(rows, axis=1)[0].format(), c.format())
        assert_equal(sum(empty, context=ArithmeticContext(format=FloatFormat(67))).precision(), 67)
    var direct = SparseBatch[Float].from_dense(d[:0], fill=Float.infinity())
    assert_equal(sum(direct).format(), c.format())
    assert_equal(sum(SparseBatch[Float](shape=[0], fill=b)).precision(), 128)


def test_empty_complex_component_formats_round_trip() raises:
    var a = Float(1, context=ArithmeticContext(format=FloatFormat(23)))
    var b = Float(2, context=ArithmeticContext(format=FloatFormat(37)))
    var z = Complex(a, b)
    var d = Batch[Complex](z)
    var x = SparseBatch[Complex].from_dense(d, fill=z)
    var empty = x.reshape([1])[:0]
    for value in [sum(empty), sum_tree(empty), sum_sequential(empty),
                  sum(x.to_dense().reshape([1])[:0]), sum(empty.to_dense())]:
        assert_equal(value.real_format(), a.format())
        assert_equal(value.imag_format(), b.format())


def test_sequential_prefix_limits_and_traps() raises:
    for precision in [3, 4, 6, 8]:
        var n = 1 << precision
        for mode in [RoundingMode.nearest_even, RoundingMode.toward_zero, RoundingMode.away_from_zero,
                     RoundingMode.toward_negative, RoundingMode.toward_positive]:
            var c = ArithmeticContext(format=FloatFormat(precision, emin=-6, emax=9), rounding=mode)
            for length in [n - 1, n, n + 1, 2 * n + 3]:
                for fill in [Float(-2), Float(1), Float("0.125"), Float("0.375"),
                             Float.zero(negative=True), Float(128), Float("0.015625"), Float(-32)]:
                    var x = SparseBatch[Float](shape=[length], fill=fill)
                    assert_true(sum_sequential(x, context=c).same_representation(
                        sum_sequential(x.to_dense(), context=c)
                    ))
    var trap = ArithmeticContext(format=FloatFormat(8), trap_inexact=True)
    var ones = SparseBatch[Float](shape=[1_000_000_000_000], fill=Float(1))
    with assert_raises(contains="logical range [256, 257)"):
        _ = sum_sequential(ones, context=trap)
    assert_equal(sum_sequential(ones, context=ArithmeticContext(format=FloatFormat(24))), Float(16777216))
    var narrow = ArithmeticContext(format=FloatFormat(8, emin=-6, emax=8), trap_overflow=True)
    with assert_raises(contains="logical range [255, 256)"):
        _ = sum_sequential(ones, context=narrow)
    var cancelled = SparseBatch[Float](shape=[264], fill=Float(-2), indices=[0, 1],
                                        values=[Float(5), Float(-5)])
    with assert_raises(contains="logical range [258, 259)"):
        _ = sum_sequential(cancelled, context=trap)


def test_equal_positions_preserve_view_slots_and_large_fill() raises:
    var big = Integer(2) ** Integer(200)
    var x = SparseBatch[Integer](shape=[3, 3], fill=big, indices=[0, 2, 4, 6, 8],
                                  values=[1, 2, 3, 4, 5])
    var y = x.transpose()
    assert_equal(add(x, y).values(), [Integer(2), Integer(6), Integer(6), Integer(6), Integer(10)])
    assert_equal(sum(x), big * 4 + 15)
    assert_equal(sum(x, axis=1).to_dense().to_list(), sum(x.to_dense(), axis=1).to_list())
    assert_equal(y[8:0:-2].values(), [Integer(5), Integer(2), Integer(3), Integer(4)])
    var z = SparseBatch[Integer](shape=[3, 3], fill=big, indices=[0, 2, 4, 6, 7],
                                  values=[1, 2, 3, 4, 5])
    assert_equal(add(x, z).to_dense().to_list(), add(x.to_dense(), z.to_dense()).to_list())


def test_sparse_sum_separated_runs_and_parallel_first_failure() raises:
    var positions = List[Int]()
    var values = List[Float]()
    var c = ArithmeticContext(format=FloatFormat(24, emin=-40, emax=40))
    for i in range(4096):
        positions.append(4 * i)
        values.append(Float(2))
    var old = get_num_threads()
    try:
        for workers in [1, 4]:
            set_num_threads(workers)
            var x = SparseBatch[Float](shape=[16384], fill=Float(1), indices=positions, values=values)
            assert_equal(sum(x), Float(20480))
            values[64] = Float(2, context=c)
            var y = SparseBatch[Float](shape=[16384], fill=Float(1), indices=positions, values=values)
            with assert_raises(contains="Float sum element 256:"):
                _ = sum(y)
            values[64] = Float(2)
    finally:
        set_num_threads(old)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
