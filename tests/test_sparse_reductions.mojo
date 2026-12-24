"""Sparse reduction lanes agree with logical dense traversal."""

from std.testing import TestSuite, assert_equal, assert_raises, assert_true
from std.memory import ArcPointer
import apn_mojo as math
from apn_mojo.batch._lanes import _LanePlan, _Lanes
from apn_mojo.batch._layout import _FlatLayout
from apn_mojo.batch._sparse_lanes import _SparseRuns
from apn_mojo.batch.value import _UnaryBatch
from apn_mojo.batch._exact_reduce import _exact_fold
from apn_mojo import (
    ArithmeticContext, Ball, Batch, Complex, Float, FloatFormat, Integer, Rational,
    RoundingMode, SparseBatch, SparseMask, batch, get_num_threads, set_num_threads,
)


def test_sparse_lane_borrows_outlive_source_and_keep_payload_counts() raises:
    var fill = Integer(1) << 193
    var stored = fill + 1
    for axis in [0, 1]:
        var source = SparseBatch[Integer](
            shape=[3, 4], fill=fill, indices=[0, 7, 8], values=[stored, stored, stored],
        )
        var plan = _LanePlan.over(_FlatLayout(source.shape()), [axis])
        var runs = ArcPointer(_SparseRuns[Integer](source, plan))
        var lanes = _Lanes[Integer, True](runs^, plan^)
        _ = source^
        var explicit_count = stored._storage[Integer._Shared].count()
        var fill_count = fill._storage[Integer._Shared].count()
        var cursor = lanes.pieces(0, 0, lanes.length())
        ref first = lanes.piece(0, cursor.at(0))
        ref second = lanes.piece(0, cursor.at(1))
        comptime assert not origin_of(first).mut and not origin_of(second).mut
        assert_equal(first, stored)
        assert_equal(second, fill)
        assert_equal(first._storage[Integer._Shared].count(), explicit_count)
        assert_equal(second._storage[Integer._Shared].count(), fill_count)
        # Start inside a lane, including a permuted lane ending in a stored slot.
        var tail = lanes.pieces(0, 1, lanes.length())
        assert_equal(lanes.piece(0, tail.at(1)), fill)
        assert_equal(lanes.piece(0, tail.at(2)), stored if axis == 0 else fill)
        assert_equal(first, lanes.at(0, 0))
        assert_equal(second, lanes.at(0, 1))


def test_exact_sparse_reductions() raises:
    var x = SparseBatch[Integer](shape=[2, 3], fill=-3, indices=[1, 4], values=[0, 3])
    assert_equal(math.sum(x), Integer(-9))
    assert_equal(math.prod(x), Integer(0))
    assert_equal(math.min(x), Integer(-3))
    assert_equal(math.max(x), Integer(3))
    assert_equal(math.argmin(x), Integer(0))
    assert_equal(math.argmax(x), Integer(4))
    var sums = batch.sum(x, axis=-1, keepdims=True)
    comptime assert type_of(sums) == SparseBatch[Integer]
    assert_equal(sums.shape(), [2, 1])
    assert_equal(sums.values(), [Integer(-6), Integer(-3)])
    assert_equal(math.sum(x, axis=0).to_dense().to_list(), [Integer(-6), Integer(3), Integer(-6)])
    assert_equal(math.prod(x, axis=1).values(), [Integer(0), Integer(27)])
    assert_equal(math.argmin(x, axis=0).to_dense().to_list(), [Integer(0), Integer(0), Integer(0)])
    assert_equal(math.argmax(x, axis=0).to_dense().to_list(), [Integer(0), Integer(1), Integer(0)])


def test_rational_weighted_runs() raises:
    var a = SparseBatch[Rational](shape=[5], fill=Rational(1, 3), indices=[3], values=[Rational(-2)])
    assert_equal(math.sum(a), Rational(-2, 3))
    assert_equal(math.prod(a), Rational(-2, 81))
    assert_equal(math.argmin(a), Integer(3))
    assert_equal(math.max(a), Rational(1, 3))


def test_rounded_runs() raises:
    var x = SparseBatch[Float](shape=[20], fill=Float(3), indices=[2, 10], values=[Float(2), Float(-5)])
    assert_equal(math.sum(x), Float(51))
    assert_equal(math.argmax(x), Integer(0))
    assert_equal(math.min(x), Float(-5))
    var z = SparseBatch[Complex](shape=[3], fill=Complex(1, -2))
    assert_equal(math.sum(z), Complex(3, -6))
    var b = SparseBatch[Ball](shape=[8], fill=Ball(5))
    assert_true(math.max(b).same_representation(math.max(b.to_dense())))


def test_ordered_rounding_is_explicit() raises:
    var c = ArithmeticContext(format=FloatFormat(3))
    var x = SparseBatch[Float](shape=[4], fill=Float(1), indices=[0, 3], values=[Float(8), Float(-8)])
    assert_equal(math.sum(x, context=c), Float(2))
    assert_equal(math.sum_sequential(x, context=c), Float(0))
    assert_equal(math.sum_tree(x, context=c), Float(1))
    var z = SparseBatch[Complex](
        shape=[4], fill=Complex(1, 1), indices=[0, 3], values=[Complex(8, 8), Complex(-8, -8)],
    )
    assert_equal(math.sum(z, context=c), Complex(2, 2))
    assert_equal(math.sum_sequential(z, context=c), Complex(0))
    assert_equal(math.sum_tree(z, context=c), Complex(1, 1))


def test_mask_selection() raises:
    var x = SparseBatch[Integer](shape=[2, 3], fill=-3, indices=[1, 4], values=[0, 3])
    var mask = SparseMask(shape=[2, 3], fill=False, indices=[0, 1, 3])
    assert_equal(x[mask].indices(), [1])
    assert_equal(x[~mask].indices(), [1])
    assert_equal(math.sum_sequential(x[mask]), Integer(-6))
    assert_equal(math.sum_tree(x[~mask]), Integer(-3))
    with assert_raises(contains="mask shape"):
        _ = x[SparseMask(shape=[6], fill=True)]


def test_huge_width_and_kept_axes() raises:
    var n = 1_000_000_000_000
    var x = SparseBatch[Integer](shape=[n, 2], fill=2, indices=[1, 2 * n - 1], values=[-1, 0])
    assert_equal(math.sum(x), Integer(4 * n - 5))
    assert_equal(math.prod(x), Integer(0))
    assert_equal(math.argmax(x), Integer(0))
    assert_equal(math.argmin(x), Integer(1))
    var rows = math.sum(x, axis=1)
    assert_equal(rows.shape(), [n])
    assert_equal(rows.stored_count(), 2)
    assert_equal(rows.fill_value().value(), Integer(4))
    assert_equal(rows[0], Integer(1))
    assert_equal(rows[-1], Integer(2))
    var y = SparseBatch[Float](shape=[n], fill=Float(0), indices=[n - 1], values=[Float(7)])
    assert_equal(math.sum(y), Float(7))
    assert_equal(math.sum_tree(y), Float(7))
    assert_equal(math.sum_sequential(y), Float(7))


def test_empty_selections_rank_zero_and_no_axes() raises:
    var x = SparseBatch[Integer](shape=[2, 0, 3], fill=7)
    assert_equal(math.sum(x), Integer(0))
    assert_equal(math.prod(x), Integer(1))
    assert_equal(math.max(x, axis=0).size(), 0)
    var sums = math.sum(x, axis=1, keepdims=True)
    assert_equal(sums.shape(), [2, 1, 3])
    assert_equal(sums.stored_count(), 0)
    assert_equal(sums[4], Integer(0))
    assert_equal(math.prod(x, axis=[-2, -1])[0], Integer(1))
    with assert_raises(contains="empty"):
        _ = math.min(x, axis=1)
    with assert_raises(contains="empty"):
        _ = math.argmax(x)
    with assert_raises(contains="twice"):
        _ = math.sum(x, axis=[1, -2])
    with assert_raises():
        _ = math.sum_tree(x, axis=3)
    var empty = SparseBatch[Float](shape=[0], fill=Float(1))
    assert_true(math.sum(empty).same_representation(math.sum(empty.to_dense())))
    assert_true(math.sum_sequential(empty).same_representation(math.sum_sequential(empty.to_dense())))
    assert_true(math.sum_tree(empty).same_representation(math.sum_tree(empty.to_dense())))
    var scalar = SparseBatch[Integer](shape=[], fill=4)
    assert_equal(math.sum(scalar), Integer(4))
    assert_equal(math.sum(scalar, axis=[])[()], Integer(4))
    assert_equal(math.argmin(scalar), Integer(0))
    var full = SparseBatch[Integer](shape=[2], fill=0, indices=[0, 1], values=[-8, 7])
    assert_true(not full.fill_value())
    assert_equal(math.sum(full, axis=[]).values(), full.values())
    assert_equal(math.sum(full, axis=0)[()], Integer(-1))
    assert_equal(math.sum(full[SparseMask(shape=[2], fill=False)]), Integer(0))


def test_all_exception_patterns_and_axis_permutations() raises:
    for pattern in range(256):
        var positions = List[Int]()
        var entries = List[Integer]()
        for i in range(8):
            if pattern & (1 << i):
                positions.append(i)
                entries.append(Integer(i % 5 - 2))
        var x = SparseBatch[Integer](shape=[2, 2, 2], fill=3, indices=positions, values=entries)
        var d = x.to_dense()
        for axis in range(3):
            assert_equal(math.sum(x, axis=axis).to_dense().to_list(), math.sum(d, axis=axis).to_list())
            assert_equal(math.prod(x, axis=axis).to_dense().to_list(), math.prod(d, axis=axis).to_list())
            assert_equal(math.argmax(x, axis=axis).to_dense().to_list(), math.argmax(d, axis=axis).to_list())
            assert_equal(math.argmin(x, axis=axis).to_dense().to_list(), math.argmin(d, axis=axis).to_list())
        var sums = math.sum(x, axis=[2, 0], keepdims=True)
        assert_equal(sums.shape(), [1, 2, 1])
        assert_equal(sums.to_dense().to_list(), math.sum(d, axis=[0, -1]).to_list())
        assert_equal(math.min(x, axis=[2, 0]).to_dense().to_list(), math.min(d, axis=[0, 2]).to_list())
        assert_equal(math.max(x, axis=[1, 2]).to_dense().to_list(), math.max(d, axis=[1, 2]).to_list())


def test_mask_both_fills_and_huge_selection() raises:
    var n = 1_000_000_000_000
    var x = SparseBatch[Integer](shape=[n], fill=2, indices=[1, 21, n - 2], values=[0, 4, 3])
    var mask = SparseMask(shape=[n], fill=True, indices=[0, 1, n - 1])
    assert_equal(x[mask].shape(), [n - 3])
    assert_equal(x[mask].indices(), [19, n - 4])
    assert_equal(math.sum(x[mask]), Integer(2 * (n - 3) + 3))
    assert_equal(math.sum(x[~mask]), Integer(4))
    var y = SparseBatch[Float](shape=[4], fill=Float.infinity(), indices=[0, 2], values=[Float(2), Float(-3)])
    assert_equal(math.sum(y[y.is_finite()]), Float(-1))


def test_trillion_nonzero_fills_and_maximum_extent() raises:
    var n = 1_000_000_000_000
    var x = SparseBatch[Float](shape=[n], fill=Float(-3), indices=[2, n - 3], values=[Float(0), Float(3)])
    var expected = Float(-3 * n + 9)
    assert_equal(math.sum(x), expected)
    assert_equal(math.sum_sequential(x), expected)
    assert_equal(math.sum_tree(x), expected)
    var z = SparseBatch[Complex](shape=[n], fill=Complex(1, -2))
    assert_equal(math.sum_sequential(z), Complex(n, -2 * n))
    assert_equal(math.sum_tree(z), Complex(n, -2 * n))
    var huge = SparseBatch[Float](shape=[Int.max], fill=Float(1))
    assert_equal(math.sum(huge), Float(Int.max))
    assert_equal(math.sum_tree(huge), Float(Int.max))
    assert_equal(math.sum_sequential(huge), Float(Int.max))
    var odd = SparseBatch[Rational](shape=[Int.max], fill=Rational(-1))
    assert_equal(math.prod(odd), Rational(-1))


def test_all_rounding_modes_and_irregular_trees() raises:
    for length in [1, 2, 3, 7, 8, 9, 17, 63, 65, 129, 257]:
        for fill in [Float.zero(negative=True), Float("0.125"), Float(-3), Float("0.5625")]:
            var x = SparseBatch[Float](shape=[length], fill=fill, indices=[length // 2], values=[Float(7)])
            var dense = x.to_dense()
            for mode in [RoundingMode.nearest_even, RoundingMode.toward_zero,
                         RoundingMode.toward_positive, RoundingMode.toward_negative,
                         RoundingMode.away_from_zero]:
                for precision in [3, 11, 80]:
                    var c = ArithmeticContext(format=FloatFormat(precision), rounding=mode)
                    assert_true(math.sum(x, context=c).same_representation(math.sum(dense, context=c)))
                    assert_true(math.sum_tree(x, context=c).same_representation(math.sum_tree(dense, context=c)))
                    assert_true(math.sum_sequential(x, context=c).same_representation(
                        math.sum_sequential(dense, context=c)
                    ))


def test_signed_zero_nan_first_tie_and_unused_fill() raises:
    var neg = Float.zero(negative=True)
    for length in [1, 2, 3, 4, 7, 8]:
        var zeros = SparseBatch[Float](shape=[length], fill=neg)
        var d = zeros.to_dense()
        assert_true(math.sum_tree(zeros).same_representation(math.sum_tree(d)))
        assert_true(math.sum_sequential(zeros).same_representation(math.sum_sequential(d)))
        assert_true(math.sum(zeros).signbit())
    var special = SparseBatch[Float](shape=[260], fill=neg, indices=[1, 129, 220],
                                     values=[Float.zero(), Float.nan(), Float.nan()])
    assert_equal(math.argmax(special), Integer(129))
    assert_equal(math.argmin(special), Integer(129))
    assert_true(math.max(special).is_nan())
    assert_true(math.sum(special).is_nan())
    var ties = SparseBatch[Float](shape=[260], fill=neg, indices=[1], values=[Float.zero()])
    assert_true(math.min(ties).signbit())
    assert_true(math.max(ties).signbit())
    var x = SparseBatch[Float](shape=[3], fill=Float.nan(), indices=[0, 1, 2],
                               values=[Float(1), Float(1), Float(2)])
    assert_equal(math.sum(x), Float(4))
    assert_equal(math.sum_tree(x), Float(4))
    assert_equal(math.sum_sequential(x), Float(4))


def test_component_precision_and_lane_pruning() raises:
    var a = ArithmeticContext(format=FloatFormat(11))
    var b = ArithmeticContext(format=FloatFormat(47))
    var x = SparseBatch[Float](shape=[4, 130], fill=Float(1, context=a),
                               indices=[9, 10, 398], values=[Float(0, context=a), Float(2, context=a), Float(1, context=b)])
    var sums = math.sum(x, axis=1)
    assert_equal(sums.indices(), [3])
    assert_equal(sums[0].precision(), 11)
    assert_equal(sums[3].precision(), 47)
    var z = SparseBatch[Complex](shape=[131, 3], fill=Complex(1, -2),
                                 indices=[0, 7, 389], values=[Complex(-3, 1), Complex(8, 1), Complex(2, 0)])
    var d = z.to_dense()
    for j in range(3):
        assert_true(math.sum(z, axis=0)[j].same_representation(math.sum(d, axis=0)[j]))
        assert_true(math.sum_sequential(z, axis=0)[j].same_representation(math.sum_sequential(d, axis=0)[j]))
        assert_true(math.sum_tree(z, axis=0)[j].same_representation(math.sum_tree(d, axis=0)[j]))


def _failure[V: _UnaryBatch, //, tree: Bool](x: V, c: ArithmeticContext) raises -> String:
    try:
        comptime if tree:
            _ = math.sum_tree(x, context=c)
        else:
            _ = math.sum_sequential(x, context=c)
    except error:
        return String(error)
    raise Error("Expected an ordered sum trap.")


def test_first_trap_in_identical_runs_and_after_gaps() raises:
    var c = ArithmeticContext(format=FloatFormat(3), trap_inexact=True)
    var x = SparseBatch[Float](shape=[17], fill=Float(1))
    assert_equal(_failure[False](x, c), _failure[False](x.to_dense(), c))
    assert_equal(_failure[True](x, c), _failure[True](x.to_dense(), c))
    var narrow = ArithmeticContext(format=FloatFormat(4, emin=-8, emax=5), trap_overflow=True)
    var z = SparseBatch[Complex](shape=[65], fill=Complex(0, 4))
    assert_equal(_failure[False](z, narrow), _failure[False](z.to_dense(), narrow))
    assert_equal(_failure[True](z, narrow), _failure[True](z.to_dense(), narrow))
    var y = SparseBatch[Float](shape=[257], fill=Float.zero(), indices=[130, 252],
                               values=[Float.infinity(), Float.infinity(negative=True)])
    var invalid = ArithmeticContext(trap_invalid=True)
    assert_equal(_failure[False](y, invalid), _failure[False](y.to_dense(), invalid))
    assert_equal(_failure[True](y, invalid), _failure[True](y.to_dense(), invalid))
    var exact = SparseBatch[Integer](shape=[1_000_000_000_000], fill=3, indices=[10], values=[-2])
    with assert_raises(contains="logical element 333333333333"):
        _ = _exact_fold[0](exact, List[Int](), True, False, 333333333333)


def test_parallel_lane_errors_and_recovery() raises:
    var positions = List[Int]()
    var values = List[Float]()
    var c = ArithmeticContext(format=FloatFormat(24, emin=-40, emax=40))
    for j in range(5000):
        if j != 4:
            var bad = j == 74 or j == 800
            positions.append(8 * j + (5 if j == 74 else 1))
            values.append(Float(1, context=c) if bad else Float(2))
    var x = SparseBatch[Float](shape=[5000, 8], fill=Float.zero(), indices=positions, values=values)
    var old = get_num_threads()
    try:
        for workers in [1, 4]:
            set_num_threads(workers)
            with assert_raises(contains="element 5"):
                _ = math.sum(x, axis=1)
            with assert_raises(contains="element 5"):
                _ = math.sum_sequential(x, axis=1)
            with assert_raises(contains="element 5"):
                _ = math.sum_tree(x, axis=1)
            assert_equal(math.sum(x, context=c), Float(9996))
    finally:
        set_num_threads(old)


def test_ordered_cursor_reuses_only_complete_uniform_subtrees() raises:
    # At the root, the left half finishes on a run covering the right
    # half. The first element still makes the two halves different.
    var x = SparseBatch[Float](shape=[8], fill=Float(2), indices=[0], values=[Float(7)])
    assert_equal(math.sum_tree(x), Float(21))
    var c = ArithmeticContext(format=FloatFormat(5))
    for n in [63, 64, 65, 127, 128, 129]:
        var a = SparseBatch[Float](
            shape=[n], fill=Float("0.125"), indices=[0, 2, 31, 32, n - 2],
            values=[Float(8), Float(-8), Float(1), Float("0.0625"), Float(-1)],
        )
        for view in [a, a[::-1], a[1::2]]:
            var d = view.to_dense()
            assert_true(math.sum_tree(view, context=c).same_representation(math.sum_tree(d, context=c)))
            assert_true(math.sum_sequential(view, context=c).same_representation(
                math.sum_sequential(d, context=c)
            ))
        var z = SparseBatch[Complex](
            shape=[n], fill=Complex(2, -1), indices=[1, 31, n - 1],
            values=[Complex(3, 5), Complex(-1, 7), Complex(0, -2)],
        )
        assert_equal(math.sum_tree(z), Complex(2 * n - 4, 13 - n))


def test_streamed_chunk_boundaries_and_permuted_lanes() raises:
    var n = 16387
    var indices = List[Int]()
    var values = List[Integer]()
    for i in range(n):
        if i % 7 == 0 or (i >= 510 and i < 518):
            indices.append(i)
            values.append(Integer(-1))
    var x = SparseBatch[Integer](shape=[n], fill=1, indices=indices, values=values)
    var old = get_num_threads()
    try:
        for workers in [1, 4]:
            set_num_threads(workers)
            for y in [x, x[::-1]]:
                assert_equal(math.sum(y), Integer(n - 2 * len(indices)))
                assert_equal(math.prod(y), Integer(-1 if len(indices) % 2 else 1))
                assert_equal(math.argmin(y), Integer(y.indices()[0]))
                assert_equal(math.argmax(y), Integer(1 if y[0] == -1 else 0))
            var a = x[:16384].reshape([2, 8192]).transpose()
            var d = a.to_dense()
            assert_equal(math.sum(a, axis=0).to_dense().to_list(), math.sum(d, axis=0).to_list())
            assert_equal(math.argmax(a, axis=0).to_dense().to_list(), math.argmax(d, axis=0).to_list())
    finally:
        set_num_threads(old)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
