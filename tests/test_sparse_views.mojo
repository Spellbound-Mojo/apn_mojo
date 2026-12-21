"""Compare composed sparse views and optional lookup with logical dense results."""

from std.testing import TestSuite, assert_equal, assert_true, assert_raises
from apn_mojo import (
    ArithmeticContext, Batch, Complex, Float, FloatFormat, Integer, Mask, Rational,
    SparseBatch, SparseMask, add, divide, sin_cos, sum, sum_sequential, sum_tree,
)


def _check(a: SparseBatch[Integer], dense: Batch[Integer]) raises:
    assert_equal(a.shape(), dense.shape())
    assert_equal(a.to_dense().to_list(), dense.to_list())
    var indices = a.indices()
    var values = a.values()
    assert_equal(len(indices), len(values))
    assert_equal(Bool(a.fill_value()), len(indices) < len(a))
    var last = -1
    for i in range(len(indices)):
        assert_true(indices[i] > last)
        last = indices[i]
        assert_equal(values[i], dense[last])
    var fast = a.with_lookup_index()
    for i in range(len(dense)):
        assert_equal(a[i], dense[i])
        assert_equal(fast[i], dense[i])
    assert_equal(sum(a), sum(dense))


def _matrix() raises -> SparseBatch[Integer]:
    return SparseBatch[Integer](
        shape=[2, 3, 4], fill=-7, indices=[0, 2, 3, 4, 9, 11, 12, 13, 16, 21, 23],
        values=[0, 2, 3, 4, 9, 11, 12, 13, 16, 21, 23],
    )


def test_composed_views_share_payload() raises:
    var a = _matrix()
    var d = a.to_dense()
    var b = a.transpose([2, 0, 1]).slice(-1, step=-1).at(1, -1)
    _check(b, d.transpose([2, 0, 1]).slice(-1, step=-1).at(1, -1))
    assert_true(a._owner.ptr() == b._owner.ptr())
    var c = b.reshape([2, 6])
    assert_true(c._data[].points.ptr() == b._data[].points.ptr())
    assert_true(c._owner.ptr() == a._owner.ptr())
    _check(c.transpose(), b.to_dense().reshape([2, 6]).transpose())
    _check(a.transpose([-1, 0, 1]).transpose([1, 2, 0]), d)
    _check(a[2:16], d[2:16])
    _check(a[::-2], d[::-2])
    _check(_matrix().transpose()[19:0:-3], d.transpose()[19:0:-3])


def test_checked_axis_views() raises:
    var a = _matrix()
    var d = a.to_dense()
    for axis in range(3):
        for i in range(d.shape()[axis]):
            _check(a.at(axis, i), d.at(axis, i))
        for step in [-4, -2, -1, 1, 2, 4]:
            _check(a.slice(axis, step=step), d.slice(axis, step=step))
            _check(a.slice(axis, -2, 0, step), d.slice(axis, -2, 0, step))
    with assert_raises(contains="size"):
        _ = a.reshape([1000])
    with assert_raises(contains="transpose"):
        _ = a.transpose([0, 1, -2])
    with assert_raises(contains="transpose"):
        _ = a.transpose([1])
    with assert_raises(contains="axis"):
        _ = a.at(-4, 0)
    with assert_raises(contains="index"):
        _ = a.at(1, 3)
    with assert_raises(contains="step"):
        _ = a.slice(0, step=0)


def test_sparse_mask_views() raises:
    var mask = SparseMask(shape=[2, 3, 4], fill=True, indices=[1, 3, 4, 6, 7, 15, 19, 21])
    var a = _matrix()
    for x in [mask, ~mask]:
        var d = x.to_dense()
        var y = x.with_lookup_index().transpose([2, 0, 1]).at(1, 1)
        var dense = d.transpose([2, 0, 1]).at(1, 1)
        assert_equal(y.to_dense().to_list(), dense.to_list())
        assert_equal(y[::-2].to_dense().to_list(), dense[::-2].to_list())
        assert_equal(y.reshape([6, 2]).shape(), [6, 2])
        assert_equal(y[2:8].count(), dense[2:8].count())
        assert_equal(a.transpose()[x.transpose()].to_dense().to_list(), a.to_dense().transpose()[d.transpose()].to_list())
        var flipped = x.slice(1, step=-1)
        for i in range(2):
            for j in range(3):
                for k in range(4):
                    assert_equal(flipped[i, j, k], x[i, 2 - j, k])


def test_bitmap_boundaries_and_storage_budget() raises:
    var x = SparseBatch[Integer](shape=[3, 43], fill=1, indices=[0, 2, 63, 64, 127, 128], values=[2, 3, 4, 5, 6, 7])
    var fast = x.with_lookup_index()
    assert_true(fast._data[].lookup)
    assert_true(not x._data[].lookup)
    assert_true(fast._data[].points.ptr() == x._data[].points.ptr())
    assert_true(fast._owner.ptr() == x._owner.ptr())
    assert_true(fast.reshape([129])._data[].lookup)
    assert_true(not fast.transpose()._data[].lookup)
    _check(fast, x.to_dense())
    _check(fast.transpose().with_lookup_index(), x.to_dense().transpose())
    var mask = SparseMask(shape=x.shape(), fill=False, indices=x.indices()).with_lookup_index()
    for i in range(len(x)):
        assert_equal(mask[i], x[i] != 1)
        assert_equal((~mask)[i], x[i] == 1)
    var thin = SparseBatch[Integer](shape=[129], fill=1, indices=[0, 2, 63, 64, 127], values=[2, 3, 4, 5, 6])
    assert_true(not thin.with_lookup_index()._data[].lookup)


def test_empty_axes_scalars_and_extreme_steps() raises:
    var empty = SparseBatch[Float](shape=[Int.max, 0, Int.max], fill=Float.infinity())
    var y = empty.at(0, -1).transpose().slice(0, step=-1)
    assert_equal(y.shape(), [Int.max, 0])
    assert_true(not y.fill_value())
    assert_equal(y[:].shape(), [0])
    with assert_raises(contains="index"):
        _ = empty.at(1, 0)
    with assert_raises(contains="negative"):
        _ = empty.reshape([-1, 0])
    var full = SparseBatch[Integer](shape=[2], fill=7, indices=[0, 1], values=[4, 3])
    assert_true(not full[::-1].fill_value())
    var one = full[::-1].at(0, -1)
    assert_equal(one.shape(), [])
    assert_equal(one[()], 4)
    assert_equal(one.transpose()[()], 4)
    assert_equal(one.reshape([1, 1])[0, 0], 4)
    var scalar = SparseBatch[Integer](shape=[], fill=42)
    assert_equal(scalar.transpose([])[()], 42)
    assert_equal(scalar[::-1].shape(), [1])
    assert_equal(scalar[::-1][0], 42)
    with assert_raises(contains="axis"):
        _ = scalar.slice(0)
    var x = _matrix()
    _check(x.slice(-1, step=Int.min), x.to_dense().slice(-1, step=Int.min))
    _check(x[::Int.max], x.to_dense()[::Int.max])


def test_large_sparse_extents_and_composed_offsets() raises:
    var n = 1_000_000_000_000
    var x = SparseBatch[Integer](shape=[n, 3], fill=0, indices=[0, n * 3 - 2], values=[4, 7])
    var a = x.with_lookup_index()
    assert_true(not a._data[].lookup)
    assert_equal(a.transpose().indices(), [0, 2 * n - 1])
    var b = a.slice(0, step=-1).at(1, 1)
    assert_equal(b.shape(), [n])
    assert_equal(b.indices(), [0])
    assert_equal(b[0], 7)
    assert_equal(sum(b), 7)
    assert_equal(a.at(0, -1).indices(), [1])
    var huge = SparseBatch[Integer](shape=[Int.max], fill=2, indices=[0, Int.max - 1], values=[4, 9])
    assert_equal(huge.with_lookup_index()[::-1][0], 9)
    assert_equal(huge.slice(0, step=Int.max)[0], 4)
    assert_equal(huge[-2:].indices(), [1])
    assert_equal(huge[-2:][1], 9)


def test_views_preserve_metadata_unused_fills_and_arithmetic() raises:
    var zero = Float.zero(negative=True)
    var high = ArithmeticContext(format=FloatFormat(185))
    var x = SparseBatch[Float](shape=[2, 3], fill=Float.infinity(), indices=[0, 1, 2, 5],
                               values=[zero, Float(1, context=high), Float(0), Float.nan()])
    var row = x.at(0, 0)[::-1].with_lookup_index()
    assert_true(not row.fill_value())
    assert_true(row[2].signbit() and not row[0].signbit())
    assert_equal(row[1].precision(), 185)
    assert_true(x.transpose()[2, 1].is_nan())
    assert_equal(x.transpose().is_finite().indices(), [0, 2, 4])
    var s, c = sin_cos(row, context=ArithmeticContext(trap_invalid=True))
    assert_true(s[2].signbit())
    assert_equal(c[0], Float(1))
    assert_equal(row.broadcast_to([3, 3], max_stored=9)[2, 1].precision(), 185)
    var dense = row.to_dense()
    assert_true(sum(row).same_representation(sum(dense)))
    assert_true(sum_tree(row).same_representation(sum_tree(dense)))
    assert_true(sum_sequential(row).same_representation(sum_sequential(dense)))
    var a = _matrix().transpose().slice(1, step=-1)
    var v = a.at(0, -1).with_lookup_index()
    _check(add(a, v), add(a.to_dense(), v.to_dense()))
    _check(sum(a, axis=[0, -1]), sum(a.to_dense(), axis=[0, -1]))


def test_exception_coordinates_are_view_relative() raises:
    var x = SparseBatch[Integer](shape=[2, 4], fill=3, indices=[1, 6], values=[0, 0])
    var y = x.transpose().slice(0, step=-1).with_lookup_index()
    assert_equal(y.indices(), [3, 4])
    with assert_raises(contains="mapped index 1: vmap failed at mapped index 1"):
        _ = divide(1, y)
    var numerator = SparseBatch[Integer](shape=[2], fill=4)
    with assert_raises(contains="mapped index 1: vmap failed at mapped index 1"):
        _ = divide(numerator, y)
    assert_equal(sum(y), 18)


def test_all_three_axis_permutations_and_fills() raises:
    var permutations: List[List[Int]] = [[0, 1, 2], [0, 2, 1], [1, 0, 2],
                                         [1, 2, 0], [2, 0, 1], [2, 1, 0]]
    for pattern in range(256):
        var positions = List[Int]()
        var values = List[Integer]()
        for i in range(8):
            if pattern & (1 << i):
                positions.append(i)
                values.append(Integer(i))
        var x = SparseBatch[Integer](shape=[2, 2, 2], fill=-1, indices=positions, values=values)
        var d = x.to_dense()
        var mask = SparseMask(shape=x.shape(), fill=True, indices=positions)
        for axes in permutations:
            var y = x.transpose(axes).slice(1, step=-1)
            _check(y, d.transpose(axes).slice(1, step=-1))
            var bits = mask.transpose(axes).slice(1, step=-1).with_lookup_index()
            for i in range(8):
                assert_equal(bits[i], y[i] == -1)


def test_materialized_values_and_owner_lifetime() raises:
    var a = SparseBatch[Rational](shape=[2, 2], fill=Rational(0), indices=[1, 2],
                                  values=[Rational(2, 3), Rational(1, 9)])
    var view = a.transpose().with_lookup_index()
    a = SparseBatch[Rational](shape=[1], fill=Rational(99))
    assert_equal(a[0], Rational(99))
    assert_equal(view[0, 1], Rational(1, 9))
    var copy = view.values()
    copy[0] = Rational(47)
    assert_equal(view[0, 1], Rational(1, 9))
    assert_equal(sum(view), Rational(7, 9))
    var z = SparseBatch[Complex](shape=[2, 2], fill=Complex(1, 3), indices=[1, 2],
                                 values=[Complex(2, 3), Complex(1, -5)]).transpose()
    assert_true(z[0, 1].same_representation(Complex(1, -5)))
    assert_true(sum_tree(z).same_representation(sum_tree(z.to_dense())))


def test_stable_matrix_transpose_and_column_reductions() raises:
    var large = Float("1e200")
    var x = SparseBatch[Float](
        shape=[4, 5], fill=Float(1), indices=[0, 2, 4, 7, 11, 14, 15, 19],
        values=[large, Float(-3), Float(6), Float(5), Float(2),
                Float.zero(negative=True), -large, Float(3)],
    )
    var dense = x.to_dense()
    var t = x.transpose([-1, 0])
    var bits = SparseMask(shape=x.shape(), fill=True, indices=x.indices())
    assert_equal(bits.transpose().to_dense().to_list(), bits.to_dense().transpose().to_list())
    for j in range(5):
        for i in range(4):
            assert_true(t[j, i].same_representation(x[i, j]))
        assert_true(sum(t, axis=1)[j].same_representation(sum(dense, axis=0)[j]))
        assert_true(sum_tree(x, axis=0)[j].same_representation(sum_tree(dense, axis=0)[j]))
        assert_true(sum_sequential(x, axis=0)[j].same_representation(
            sum_sequential(dense, axis=0)[j]
        ))
    var wide = SparseMask(shape=[3, 1_000_000_000_000], fill=False, indices=[8, 2_000_000_000_007])
    assert_equal(wide.transpose().indices(), [23, 24])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
