"""Sparse coordinate merging, checked expansion and logical failure order."""

from std.sys import size_of
from std.testing import TestSuite, assert_equal, assert_raises, assert_true
import apn_mojo as math
from apn_mojo.batch.functions import _align
from apn_mojo import (
    ArithmeticContext, Ball, BallContext, Complex, ComplexBall, Float, FloatFormat,
    Integer, Rational, SparseBatch, batch, get_num_threads, set_num_threads,
)


def test_common_fill_and_sorted_union() raises:
    var a = SparseBatch[Integer](shape=[2, 4], fill=3, indices=[0, 2, 4, 7], values=[0, 6, 1, 4])
    var b = SparseBatch[Integer](shape=[2, 4], fill=5, indices=[1, 2, 7], values=[0, 2, 9])
    var total = math.add(left=a, right=b)
    comptime assert type_of(total) == SparseBatch[Integer]
    assert_equal(total.fill_value().value(), Integer(8))
    assert_equal(total.indices(), [0, 1, 4, 7])
    assert_equal(total.values(), [Integer(5), Integer(3), Integer(6), Integer(13)])
    var difference = batch.subtract(b, a)
    var dense = math.subtract(b.to_dense(), a.to_dense())
    for i in range(len(dense)):
        assert_equal(difference[i], dense[i])
    assert_equal(math.subtract(a, a).stored_count(), 0)
    assert_equal(math.multiply(a, b)[0], Integer(0))


def test_unused_fill_combinations_and_empty_axes() raises:
    # Each fill is used individually, but their product (infinity * zero)
    # would trap. Their exception sets together cover the entire shape.
    var x = SparseBatch[Float](shape=[2], fill=Float.infinity(), indices=[0], values=[Float(2)])
    var y = SparseBatch[Float](shape=[2], fill=Float(0), indices=[1], values=[Float(3)])
    var trap = ArithmeticContext(trap_invalid=True)
    var z = math.multiply(x, y, context=trap)
    assert_true(not z.fill_value())
    assert_equal(z.stored_count(), 2)
    assert_true(z[0].is_zero() and z[1].is_infinite())
    var full = SparseBatch[Integer](shape=[], fill=0, indices=[0], values=[2])
    var scalar = SparseBatch[Integer](shape=[], fill=5)
    var quotient = math.divide(scalar, full)
    assert_equal(quotient.shape(), [])
    assert_equal(quotient[()], Rational(5, 2))
    assert_true(not quotient.fill_value())
    var empty = SparseBatch[Integer](shape=[0, 1], fill=0)
    var zeros = SparseBatch[Integer](shape=[1, 7], fill=0)
    var result = math.divide(empty, zeros)
    assert_equal(result.shape(), [0, 7])
    assert_true(not result.fill_value())
    assert_equal(full.broadcast_to([0], max_stored=0).stored_count(), 0)


def test_sparse_broadcast_matches_dense_operators() raises:
    var x = SparseBatch[Integer](shape=[2, 1, 3, 1], fill=-1, indices=[0, 2, 4], values=[1, 2, 3])
    var y = SparseBatch[Integer](shape=[3, 1, 4], fill=2, indices=[1, 3, 8], values=[3, 4, 5])
    var result = math.subtract(left=x, right=y)
    var expected = batch.subtract(x.to_dense(), y.to_dense())
    assert_equal(result.shape(), [2, 3, 3, 4])
    var xs = x.broadcast_to(result.shape(), max_stored=36)
    var ys = y.broadcast_to(result.shape(), max_stored=18)
    var manual = math.subtract(xs, ys)
    assert_equal(result.indices(), manual.indices())
    assert_equal(result.values(), manual.values())
    for i in range(len(expected)):
        assert_equal(result[i], expected[i])
    assert_equal(xs.stored_count(), 36)
    assert_equal(ys.stored_count(), 18)
    assert_equal(x.indices(), [0, 2, 4])
    var full = SparseBatch[Integer](shape=[1, 2], fill=0, indices=[0, 1], values=[9, 10])
    var spread = full.broadcast_to([2, 2], max_stored=4)
    assert_true(not spread.fill_value())
    assert_equal(spread.values(), [Integer(9), Integer(10), Integer(9), Integer(10)])


def _pattern(mask: Int, rank: Int, offset: Int) raises -> SparseBatch[Integer]:
    var shape = List[Int]()
    var count = 1
    for i in range(rank):
        var axis = rank - i - 1
        var width = 1 if (mask >> axis) & 1 else 2 + axis % 2
        shape.append(width)
        count *= width
    var indices = List[Int]()
    var entries = List[Integer]()
    for i in range(count):
        if (i + mask + offset) % 3 != 0:
            indices.append(i)
            entries.append(Integer(i + 8 * offset))
    return SparseBatch[Integer](shape=shape, fill=Integer(-offset), indices=indices, values=entries)


def test_sparse_broadcast_all_singleton_axis_patterns() raises:
    # Vary missing leading dimensions independently of inner singleton axes.
    for r in range(1, 6):
        for s in range(1, 6):
            for i in range(1 << r):
                var a = _pattern(i, r, 1)
                for j in range(1 << s):
                    var b = _pattern(j, s, 2)
                    var z = math.subtract(a, b)
                    var dense = batch.subtract(a.to_dense(), b.to_dense())
                    assert_equal(z.shape(), dense.shape())
                    for k in range(len(z)):
                        assert_equal(z[k], dense[k])


def test_broadcast_rewinds_nonempty_groups_across_large_gaps() raises:
    # Only the first and last source groups have any exceptions. The outer
    # axes rewind both groups, while the inner axis repeats just one group.
    var rows = 1_000_000_000
    var x = SparseBatch[Integer](
        shape=[rows, 1, 3], fill=0, indices=[0, 2, 3 * rows - 2], values=[7, 8, 9],
    )
    var shape: List[Int] = [2, 3, rows, 4, 3]
    var expected = List[Int]()
    var values = List[Integer]()
    for outer in range(6):
        var start = outer * rows * 12
        for j in range(4):
            expected.append(start + 3 * j)
            expected.append(start + 3 * j + 2)
            values.append(7)
            values.append(8)
        for j in range(4):
            expected.append(start + (rows - 1) * 12 + 3 * j + 1)
            values.append(9)
    var expanded = x.broadcast_to(shape, max_stored=len(expected))
    var merged = math.add(x, SparseBatch[Integer](shape=shape, fill=0))
    for result in [expanded, merged]:
        assert_equal(result.indices(), expected)
        assert_equal(result.values(), values)
        assert_equal(result[1, 2, rows - 1, 3, 1], Integer(9))
    with assert_raises(contains="max_stored"):
        _ = x.broadcast_to(shape, max_stored=len(expected) - 1)


def test_shape_validation_and_expansion_preflight() raises:
    var row = SparseBatch[Integer](shape=[1, 3], fill=1, indices=[2], values=[0])
    var large = SparseBatch[Integer](shape=[1_000_000_000_000, 1], fill=0)
    with assert_raises(contains="additional stored"):
        _ = math.divide(row, large)
    # The combined expansion can exceed the bound even when each input fits.
    var tall = SparseBatch[Integer](shape=[600_002, 1], fill=9)
    with assert_raises(contains="additional stored"):
        _ = math.clip(row, row, tall)
    with assert_raises(contains="max_stored"):
        _ = row.broadcast_to([11, 3], max_stored=10)
    with assert_raises(contains="max_stored"):
        _ = row.broadcast_to(row.shape(), max_stored=0)
    with assert_raises(contains="Cannot broadcast"):
        _ = row.broadcast_to([3], max_stored=3)
    with assert_raises(contains="Cannot broadcast shapes"):
        _ = math.add(row, SparseBatch[Integer](shape=[2, 4], fill=2))
    var wide = SparseBatch[Integer](shape=[Int.max, 1], fill=0)
    with assert_raises(contains="addressable"):
        _ = math.add(wide, row)
    # The final empty axis makes the shape valid, even though an intermediate
    # pair of operands alone would overflow.
    var a = SparseBatch[Integer](shape=[Int.max, 1, 1], fill=1)
    var b = SparseBatch[Integer](shape=[1, 2, 1], fill=2)
    var c = SparseBatch[Integer](shape=[1, 1, 0], fill=3)
    assert_equal(math.clip(a, b, c).shape(), [Int.max, 2, 0])


def test_implicit_storage_scales_with_exceptions() raises:
    var x = SparseBatch[Integer](shape=[1_000_000, 1_000_000], fill=5, indices=[7], values=[1])
    var y = SparseBatch[Integer](shape=x.shape(), fill=8, indices=[99, 999_999_999_999], values=[9, 0])
    var result = math.add(x, y)
    assert_equal(result.indices(), [7, 99, 999_999_999_999])
    assert_equal(result[-1], Integer(5))
    assert_equal(result[10], Integer(13))
    var constant = SparseBatch[Integer](shape=[1, 1], fill=2)
    assert_equal(math.multiply(constant, x).stored_count(), 1)
    assert_equal(constant.broadcast_to(x.shape(), max_stored=0)[-1], Integer(2))


def test_alignment_rows_only_store_sparse_operands() raises:
    var a = SparseBatch[Integer](shape=[4], fill=3, indices=[0, 2], values=[1, 7])
    var b = SparseBatch[Integer](shape=[4], fill=5, indices=[1, 2], values=[6, 9])
    var mixed = _align((Integer(1), a, Integer(2), b))
    var triple = _align((a, Integer(1), b, a))
    var four = _align((a, b, a, b))
    comptime assert size_of[type_of(mixed).Row]() == 2 * size_of[Int]()
    comptime assert size_of[type_of(triple).Row]() == 3 * size_of[Int]()
    comptime assert size_of[type_of(four).Row]() == 4 * size_of[Int]()
    assert_equal(mixed.indices(), [0, 1, 2])
    assert_equal(mixed.slots[0].columns[0], 0)
    assert_equal(mixed.slots[0].columns[1], -1)
    assert_equal(mixed.slots[1].columns[0], -1)
    assert_equal(mixed.slots[1].columns[1], 0)
    assert_equal(mixed.slots[2].columns[0], 1)
    assert_equal(mixed.slots[2].columns[1], 1)
    assert_equal(triple.slots[0].columns[2], 0)
    assert_equal(four.slots[1].columns[3], 0)


def test_equal_positions_share_coordinates_and_preserve_view_slots() raises:
    var x = SparseBatch[Integer](shape=[2, 2], fill=3, indices=[1, 2], values=[7, 2])
    var y = x.transpose()
    var plan = _align((Integer(0), x, Integer(9), y))
    assert_true(plan.shared)
    assert_equal(len(plan.slots), 0)
    assert_equal(len(plan.merged), 0)
    assert_equal(plan.indices(), [1, 2])
    # The two views use opposite payload slots at the same flat positions.
    var result = math.subtract(x, y)
    assert_equal(result.indices(), [1, 2])
    assert_equal(result.values(), [Integer(5), Integer(-5)])
    assert_equal(result.fill_value().value(), Integer(0))
    assert_equal(math.subtract(x, x).stored_count(), 0)
    var lower = SparseBatch[Integer](shape=[1, 2, 2], fill=1, indices=[1, 2], values=[4, 0])
    var clipped = math.clip(y, lower, x)
    assert_equal(clipped.shape(), [1, 2, 2])
    for i in range(4):
        assert_equal(clipped[i], math.clip(y[i], lower[i], x[i]))


def test_alignment_requires_all_positions_to_match_without_expansion() raises:
    var x = SparseBatch[Integer](shape=[2, 2], fill=2, indices=[0, 1], values=[3, 4])
    var row = SparseBatch[Integer](shape=[1, 2], fill=1, indices=[0, 1], values=[5, 6])
    var other = SparseBatch[Integer](shape=[2, 2], fill=8, indices=[0, 2], values=[6, 7])
    var constant = SparseBatch[Integer](shape=[2, 2], fill=8)
    assert_true(not _align((x, row)).shared)
    assert_true(not _align((row, x)).shared)
    assert_true(not _align((x, x, constant)).shared)
    var plan = _align((x, x, x, other))
    assert_true(not plan.shared)
    assert_equal(plan.indices(), [0, 1, 2])
    assert_equal(plan.gap, 3)
    assert_equal(plan.slots[2].columns[3], 1)
    assert_equal(plan.slots[2].columns[0], -1)
    var result = math.add(x, row)
    for i in range(4):
        assert_equal(result[i], x[i] + row[i % 2])


def test_alignment_checks_the_last_coordinate_in_full() raises:
    # The last position differs only in a high byte of the final Int.
    var high = 1 << 40
    var positions: List[Int] = [0, 1, 3, 5, 8, 13, 21, 34, 55]
    var values = List[Integer](length=len(positions), fill=3)
    var a = SparseBatch[Integer](shape=[high + 56], fill=0, indices=positions, values=values)
    positions[8] += high
    var b = SparseBatch[Integer](shape=a.shape(), fill=0, indices=positions, values=values)
    var result = math.add(a, b)
    assert_equal(result.stored_count(), 10)
    assert_equal(result[34], Integer(6))
    assert_equal(result[55], Integer(3))
    assert_equal(result[high + 55], Integer(3))


def test_addition_reuses_the_fill_slot_for_the_last_exception() raises:
    # One full block of exceptions plus the representative fill. A reshape
    # shares coordinates, while a newly constructed operand owns its own.
    comptime n = 1_048_576 // size_of[Integer]()
    var indices = List[Int](capacity=n)
    for i in range(n):
        indices.append(2 * i)
    var values = List[Integer](length=n, fill=2)
    var large = Integer(1) << 128
    values[n - 1] = large
    var x = SparseBatch[Integer](shape=[2 * n], fill=1, indices=indices, values=values)
    var view = x.reshape([1, 2 * n])
    var other = SparseBatch[Integer](shape=view.shape(), fill=1, indices=indices, values=values)
    var old = get_num_threads()
    try:
        for workers in [1, 4]:
            set_num_threads(workers)
            for operand in [view, other]:
                var result = math.add(x, operand)
                assert_equal(result.shape(), view.shape())
                assert_equal(result.indices(), indices)
                assert_equal(result[0, 1], Integer(2))
                assert_equal(result[0, 2 * n - 4], Integer(4))
                assert_equal(result[0, 2 * n - 2], large + large)
                assert_equal(x[2 * n - 2], large)
    finally:
        set_num_threads(old)


def test_clip_collection_across_the_block_boundary() raises:
    comptime limit = 1_048_576 // size_of[Integer]()
    var old = get_num_threads()
    try:
        for workers in [1, 4]:
            set_num_threads(workers)
            for n in [limit - 1, limit, limit + 1]:
                var gap = n // 2
                var indices = List[Int](capacity=n)
                for i in range(n):
                    indices.append(i + Int(i >= gap))
                var values = List[Integer](length=n, fill=2)
                values[gap] = 5
                values[n - 1] = -2
                var x = SparseBatch[Integer](shape=[n + 1], fill=-1, indices=indices, values=values)
                var lower = SparseBatch[Integer](
                    shape=x.shape(), fill=0, indices=indices, values=List[Integer](length=n, fill=1),
                )
                var upper = SparseBatch[Integer](
                    shape=x.shape(), fill=4, indices=indices, values=List[Integer](length=n, fill=3),
                )
                var all_kept = math.clip(x, lower, upper)
                assert_equal(all_kept.indices(), indices)
                assert_equal(all_kept[gap - 1], Integer(2))
                assert_equal(all_kept[gap], Integer(0))
                assert_equal(all_kept[gap + 1], Integer(3))
                assert_equal(all_kept[n], Integer(1))
                # A scalar lower bound makes just the last result equal the fill.
                var pruned = math.clip(x, Integer(0), upper)
                assert_equal(pruned.stored_count(), n - 1)
                assert_equal(pruned[gap + 1], Integer(3))
                assert_equal(pruned[n], Integer(0))
                assert_equal(x[n], Integer(-2))
    finally:
        set_num_threads(old)


def test_shared_positions_report_failures_at_the_logical_index() raises:
    var a = SparseBatch[Integer](shape=[2, 3], fill=1, indices=[0, 4], values=[2, 3])
    var b = SparseBatch[Integer](shape=a.shape(), fill=1, indices=[0, 4], values=[2, 0])
    with assert_raises(contains="mapped index 1: vmap failed at mapped index 1"):
        _ = math.divide(a, b)
    var c = SparseBatch[Integer](shape=a.shape(), fill=0, indices=[0, 4], values=[2, 3])
    with assert_raises(contains="mapped index 0: vmap failed at mapped index 1"):
        _ = math.divide(a, c)


def test_operand_order_across_arities() raises:
    var x = SparseBatch[Integer](shape=[2, 1], fill=4, indices=[1], values=[10])
    var lower = SparseBatch[Integer](shape=[2], fill=1, indices=[0], values=[5])
    var upper = SparseBatch[Integer](shape=[1, 2], fill=6, indices=[0], values=[8])
    var clipped = math.clip(x, lower, upper)
    var scalar = batch.clip(Integer(4), lower, upper)
    var middle = math.clip(x, Integer(2), upper)
    var last = math.clip(x, lower, Integer(7))
    for i in range(2):
        for j in range(2):
            assert_equal(clipped[i, j], math.clip(x[i], lower[j], upper[j]))
            assert_equal(scalar[0, j], math.clip(Integer(4), lower[j], upper[j]))
            assert_equal(middle[i, j], math.clip(x[i], Integer(2), upper[j]))
            assert_equal(last[i, j], math.clip(x[i], lower[j], Integer(7)))
    var a = SparseBatch[Float](shape=[2], fill=Float("0.25"), indices=[1], values=[Float("0.5")])
    var b = SparseBatch[Float](shape=[2], fill=Float(1), indices=[0], values=[Float(2)])
    var t = SparseBatch[Float](shape=[1], fill=Float(3))
    var result = math.hyp2f1(a, b, t, a)
    var mixed = batch.hyp2f1(Float(1), a, Float(3), a)
    var ctx = ArithmeticContext(format=FloatFormat(91))
    var three = math.hyp2f1(a, b, Float(3), a, context=ctx)
    for i in range(2):
        assert_equal(result[i], math.hyp2f1(a[i], b[i], t[0], a[i]))
        assert_true(three[i].same_representation(math.hyp2f1(a[i], b[i], Float(3), a[i], context=ctx)))
        assert_equal(mixed[i], math.hyp2f1(Float(1), a[i], Float(3), a[i]))


def test_first_logical_failure_includes_implicit_gaps() raises:
    var a = SparseBatch[Integer](shape=[2, 3], fill=1, indices=[1, 4], values=[3, 7])
    var b = SparseBatch[Integer](shape=[2, 3], fill=0, indices=[0, 1, 2, 5], values=[2, 3, 4, 8])
    with assert_raises(contains="mapped index 1: vmap failed at mapped index 0"):
        _ = math.divide(a, b)
    var row = SparseBatch[Integer](shape=[1, 3], fill=2, indices=[2], values=[0])
    with assert_raises(contains="mapped index 0: vmap failed at mapped index 2"):
        _ = math.divide(a, row)


def test_every_pair_of_four_position_exception_sets() raises:
    for mask in range(256):
        var left = List[Int]()
        var right = List[Int]()
        var u = List[Integer]()
        var v = List[Integer]()
        for i in range(4):
            if (mask >> i) & 1:
                left.append(i)
                u.append(Integer(i))
            if (mask >> (4 + i)) & 1:
                right.append(i)
                v.append(Integer(4 - i))
        var a = SparseBatch[Integer](shape=[4], fill=5, indices=left, values=u)
        var b = SparseBatch[Integer](shape=[4], fill=6, indices=right, values=v)
        var result = math.subtract(a, b)
        for i in range(4):
            assert_equal(result[i], a[i] - b[i])
        var full = ((mask | (mask >> 4)) & 15) == 15
        assert_equal(Bool(result.fill_value()), not full)


def test_mixed_families_context_and_representations() raises:
    var a = SparseBatch[Integer](shape=[2], fill=1, indices=[0], values=[0])
    var b = SparseBatch[Rational](shape=[2], fill=Rational(1, 2), indices=[1], values=[Rational(1, 3)])
    var exact = math.subtract(a, b)
    comptime assert type_of(exact) == SparseBatch[Rational]
    var ctx = ArithmeticContext(format=FloatFormat(91))
    var rounded = math.add(a, b, context=ctx)
    for i in range(2):
        assert_equal(exact[i], a[i] - b[i])
        assert_true(rounded[i].same_representation(math.add(a[i], b[i], context=ctx)))
        assert_equal(rounded[i].precision(), 91)
    var x = SparseBatch[Float](
        shape=[3], fill=Float(0), indices=[0, 1], values=[Float.zero(negative=True), Float.nan()],
    )
    var y = SparseBatch[Float](shape=[1], fill=Float(1))
    var product = math.multiply(x, y)
    assert_equal(product.indices(), [0, 1])
    assert_true(product[0].signbit() and product[1].is_nan() and not product[2].signbit())
    var z = SparseBatch[Complex](shape=[2], fill=Complex(1, 2), indices=[0], values=[Complex(0, 1)])
    var balls = SparseBatch[Ball](shape=[2], fill=Ball(2), indices=[1], values=[Ball(4)])
    var w = SparseBatch[ComplexBall](shape=[2], fill=ComplexBall(1, 2))
    var bc = BallContext(89)
    var zs = math.subtract(z, a)
    var bs = math.multiply(balls, a, context=bc)
    var ws = math.add(w, w, context=bc)
    for i in range(2):
        assert_true(zs[i].same_representation(math.subtract(z[i], a[i])))
        assert_true(bs[i].same_representation(math.multiply(balls[i], a[i], context=bc)))
        assert_true(ws[i].same_representation(math.add(w[i], w[i], context=bc)))


def test_parallel_failure_after_gap_and_recovery() raises:
    var positions = List[Int]()
    var values = List[Integer]()
    for i in range(5000):
        positions.append(2 * i)
        values.append(Integer(i + 1))
    var x = SparseBatch[Integer](shape=[100, 100], fill=7, indices=positions, values=values)
    var y = SparseBatch[Integer](shape=x.shape(), fill=1, indices=[3, 4105, 9776], values=[2, 0, 0])
    var old = get_num_threads()
    try:
        for workers in [1, 4]:
            set_num_threads(workers)
            with assert_raises(contains="mapped index 41: vmap failed at mapped index 5"):
                _ = math.divide(x, y)
            var total = math.add(x, y)
            for i in range(len(x)):
                assert_equal(total[i], x[i] + y[i])
    finally:
        set_num_threads(old)


def test_late_fill_replays_with_the_selected_alignment() raises:
    # The first implicit coordinate follows a whole block of Rational results.
    comptime gap = 1_048_576 // size_of[Rational]() + 3
    var indices = List[Int](capacity=gap + 1)
    for i in range(gap):
        indices.append(i)
    indices.append(gap + 1)
    var x = SparseBatch[Integer](
        shape=[gap + 2], fill=1, indices=indices, values=List[Integer](length=gap + 1, fill=2),
    )
    var values = List[Integer](length=gap + 1, fill=1)
    var same = SparseBatch[Integer](shape=x.shape(), fill=0, indices=indices, values=values)
    # A missing divisor in the prefix must take precedence over the late fill.
    values[gap - 1] = 0
    var merged = SparseBatch[Integer](shape=x.shape(), fill=0, indices=indices, values=values)
    var old = get_num_threads()
    try:
        for workers in [1, 4]:
            set_num_threads(workers)
            with assert_raises(contains=String("mapped index ", gap, ":")):
                _ = math.divide(x, same)
            with assert_raises(contains=String("mapped index ", gap - 1, ":")):
                _ = math.divide(x, merged)
            var recovered = math.divide(x, x)
            assert_equal(recovered.stored_count(), 0)
            assert_equal(recovered[gap + 1], Rational(1))
    finally:
        set_num_threads(old)


def test_broadcast_error_in_later_block() raises:
    var columns = List[Int]()
    for i in range(512):
        columns.append(2 * i)
    var x = SparseBatch[Integer](
        shape=[1, 1024], fill=1, indices=columns, values=List[Integer](length=512, fill=2),
    )
    var y = SparseBatch[Integer](shape=[256, 1], fill=1, indices=[245, 250], values=[0, 0])
    var old = get_num_threads()
    try:
        for workers in [1, 4]:
            set_num_threads(workers)
            with assert_raises(contains="mapped index 245: vmap failed at mapped index 0"):
                _ = math.divide(x, y)
            var z = math.multiply(x, y)
            assert_equal(z.stored_count(), 258 * 512)
            assert_equal(z[245, 1023], Integer(0))
            assert_equal(z[255, 1022], Integer(2))
    finally:
        set_num_threads(old)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
