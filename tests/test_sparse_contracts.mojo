"""Independent oracles for first errors and empty container formats."""

from std.testing import TestSuite, assert_equal, assert_raises
from apn_mojo import (
    ArithmeticContext, Batch, Complex, Float, FloatFormat, SparseBatch, SparseMask,
    get_num_threads, set_num_threads, sum, sum_sequential, sum_tree,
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


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
