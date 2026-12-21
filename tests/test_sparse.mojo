"""Generalized fill storage, unary mapping and logical error order."""

from std.testing import TestSuite, assert_equal, assert_raises, assert_true
from apn_mojo import (
    Integer, Rational, Float, Complex, Ball, ComplexBall, Batch, SparseBatch,
    FloatFormat, ArithmeticContext, get_num_threads, set_num_threads,
    sparse_map, batch, integer, float, complex, ball, complex_ball,
)


def test_construction_and_canonical_storage() raises:
    var positions: List[Int] = [0, 1, 3, 5]
    var values: List[Integer] = [0, 7, 15, 0]
    var a = SparseBatch[Integer](shape=[2, 3], fill=7, indices=positions, values=values)
    var snapshot = a
    positions[0] = 4
    values[2] = -2
    var stored = a.values()
    stored[0] = 111
    var indices = a.indices()
    indices[0] = 2
    var shape = a.shape()
    shape[1] = 0
    assert_equal(snapshot.shape(), [2, 3])
    assert_equal(a.size(), 6)
    assert_equal(a.ndim(), 2)
    assert_equal(a.stored_count(), 3)
    assert_equal(a.indices(), [0, 3, 5])
    assert_equal(a.values(), [Integer(0), Integer(15), Integer(0)])
    assert_equal(a[-1, 0], 15)
    assert_equal(a[0, -2], 7)
    assert_equal(a[-1], 0)
    assert_equal(a.to_dense(max_elements=6).to_list(), [Integer(0), Integer(7), Integer(7), Integer(15), Integer(7), Integer(0)])
    assert_equal(sparse_map[integer.abs](snapshot)[3], 15)


def test_rejected_coordinates_and_sizes() raises:
    with assert_raises(contains="one value"):
        _ = SparseBatch[Integer](shape=[3], fill=0, indices=[0])
    var invalid: List[List[Int]] = [[1, 1], [2, 1]]
    for indices in invalid:
        with assert_raises(contains="strictly increasing"):
            _ = SparseBatch[Integer](shape=[3], fill=0, indices=indices, values=[0, 1])
    for index in [-1, 3]:
        with assert_raises(contains="outside"):
            _ = SparseBatch[Integer](shape=[3], fill=0, indices=[index], values=[0])
    with assert_raises():
        _ = SparseBatch[Integer](shape=[-1], fill=1)
    with assert_raises():
        _ = SparseBatch[Integer](shape=[Int.max, 2], fill=1)
    var a = SparseBatch[Integer](shape=[2, 3], fill=1)
    with assert_raises():
        _ = a[0, 0, 0]
    with assert_raises():
        _ = a[-3, 1]
    with assert_raises():
        _ = a[6]
    with assert_raises():
        _ = a[()]
    with assert_raises(contains="max_elements"):
        _ = a.to_dense(max_elements=5)


def test_unused_fill_is_never_evaluated() raises:
    var trap = ArithmeticContext(trap_invalid=True)
    var inf = Float.infinity()
    var empty = SparseBatch[Float](shape=[Int.max, Int.max, 0], fill=inf)
    var no_calls = sparse_map[float.sin](empty, context=trap)
    assert_equal(len(no_calls), 0)
    assert_true(not no_calls.fill_value())
    assert_equal(no_calls.to_dense(max_elements=0).shape(), empty.shape())
    with assert_raises():
        _ = no_calls[0]
    var fully_stored = SparseBatch[Float](
        shape=[2], fill=inf, indices=[0, 1], values=[Float(0), Float(1)],
    )
    var s = sparse_map[float.sin](fully_stored, context=trap)
    assert_true(not s.fill_value())
    assert_equal(s[0], Float(0))
    assert_equal(s[1], float.sin(Float(1), context=trap))
    var rank_zero = SparseBatch[Integer](shape=[], fill=-42)
    assert_equal(rank_zero[()], -42)
    assert_equal(sparse_map[integer.abs](rank_zero).to_dense().item(), 42)
    var one = SparseBatch[Integer](shape=[], fill=9, indices=[0], values=[4])
    assert_equal(one[()], 4)
    assert_equal(sparse_map[integer.abs](one).shape(), [])


def test_sparse_large_shape_and_nonzero_output_fill() raises:
    var huge = SparseBatch[Float](
        shape=[1_000_000, 1_000_000], fill=Float(0),
        indices=[8, 999_999_999_999], values=[Float(1), Float(2)],
    )
    var y = sparse_map[float.exp](huge)
    assert_equal(y.stored_count(), 2)
    assert_equal(y.size(), 1_000_000_000_000)
    assert_equal(y[400, 800], Float(1))
    assert_equal(y[-1, -1], float.exp(Float(2)))
    assert_equal(y.fill_value().value(), Float(1))
    with assert_raises(contains="max_elements"):
        _ = y.to_dense(max_elements=1024)
    var wide = SparseBatch[Integer](shape=[Int.max], fill=-27, indices=[Int.max - 1], values=[27])
    var folded = sparse_map[integer.abs](wide)
    assert_equal(folded.stored_count(), 0)
    assert_equal(folded[-1], 27)
    with assert_raises(contains="addressable"):
        _ = folded.to_dense()


def test_representation_and_dense_views() raises:
    var zero = Float.zero()
    var negative = Float.zero(negative=True)
    var wide = Float.zero(context=ArithmeticContext(format=FloatFormat(239)))
    var xs = Batch[Float]([zero, negative, wide, zero, Float(1), zero]).reshape([2, 3]).transpose()
    var a = SparseBatch[Float].from_dense(xs, fill=zero)
    assert_equal(a.indices(), [2, 3, 4])
    assert_true(a[1, 0].signbit())
    assert_equal(a[2, 0].precision(), 239)
    var dense = a.to_dense()
    assert_equal(dense.shape(), xs.shape())
    for i in range(len(xs)):
        assert_true(dense[i].same_representation(xs[i]))
    var reversed = SparseBatch[Float].from_dense(dense[::-2], fill=zero)
    assert_equal(reversed.indices(), [1])
    var nan = Float.nan()
    var n = SparseBatch[Float](shape=[3], fill=nan, indices=[0, 1], values=[nan, zero])
    assert_equal(n.indices(), [1])
    assert_true(n[0].is_nan())
    var sine = sparse_map[float.sin](a)
    assert_true(sine[1, 0].signbit())
    var cosine = sparse_map[float.cos](a)
    assert_equal(cosine.indices(), [3, 4])
    assert_equal(cosine.fill_value().value(), Float(1))
    assert_equal(cosine[2, 0].precision(), 239)


def test_family_contexts_and_exact_inputs() raises:
    var q = Rational(1, 3)
    var x = SparseBatch[Rational](shape=[3], fill=q, indices=[0, 1], values=[Rational(2, 6), Rational(2)])
    assert_equal(x.indices(), [1])
    var c = ArithmeticContext(format=FloatFormat(83))
    var y = sparse_map[float.sin](x, context=c)
    comptime assert type_of(y) == SparseBatch[Float]
    var dense = batch.sin(x.to_dense(), context=c)
    for i in range(len(y)):
        assert_true(y[i].same_representation(dense[i]))
    with assert_raises(contains="mapped index 0"):
        _ = sparse_map[float.sin](x)
    var z = Complex(1, 2)
    var zs = SparseBatch[Complex](shape=[2], fill=z, indices=[0], values=[Complex(0)])
    assert_true(sparse_map[complex.sin](zs)[1].same_representation(complex.sin(z)))
    var b = Ball(1, q)
    var bs = SparseBatch[Ball](shape=[2], fill=b, indices=[0], values=[b])
    assert_equal(bs.stored_count(), 0)
    assert_true(sparse_map[ball.cos](bs)[0].same_representation(ball.cos(b)))
    var w = ComplexBall(z)
    var ws = SparseBatch[ComplexBall](shape=[2], fill=w, indices=[1], values=[ComplexBall(0, 1)])
    assert_true(sparse_map[complex_ball.sin](ws)[0].same_representation(complex_ball.sin(w)))


def _reject_negative(x: Integer) raises -> Integer:
    if x < 0:
        raise Error(String("negative ", x))
    return x


def test_logical_order_across_the_fill() raises:
    var xs = SparseBatch[Integer](shape=[2, 3], fill=-2, indices=[0, 1, 4], values=[1, -1, -3])
    with assert_raises(contains="mapped index 0: vmap failed at mapped index 1: negative -1"):
        _ = sparse_map[_reject_negative](xs)
    var ys = SparseBatch[Integer](shape=[2, 3], fill=-2, indices=[0, 1, 4], values=[1, 2, -3])
    with assert_raises(contains="mapped index 0: vmap failed at mapped index 2: negative -2"):
        _ = sparse_map[_reject_negative](ys)
    var zs = SparseBatch[Integer](shape=[2, 3], fill=2, indices=[0, 4], values=[1, -3])
    with assert_raises(contains="mapped index 1: vmap failed at mapped index 1: negative -3"):
        _ = sparse_map[_reject_negative](zs)
    var inf = Float.infinity()
    var inputs = SparseBatch[Float](shape=[2, 3], fill=inf, indices=[0], values=[Float(0)])
    var trap = ArithmeticContext(trap_invalid=True)
    with assert_raises(contains="mapped index 0: vmap failed at mapped index 1"):
        _ = sparse_map[float.sin](inputs, context=trap)
    with assert_raises(contains="mapped index 0: vmap failed at mapped index 1"):
        _ = batch.sin(inputs.to_dense(), context=trap)


def test_parallel_exceptions_keep_their_logical_positions() raises:
    var positions = List[Int]()
    var values = List[Integer]()
    # Fail while the first fully retained block still owns its values.
    for i in range(150000):
        positions.append(i * 3)
        values.append(Integer(-i if i == 77890 or i == 79000 else i + 1))
    var x = SparseBatch[Integer](shape=[1500, 300], fill=0, indices=positions, values=values)
    var old = get_num_threads()
    try:
        for workers in [1, 4]:
            set_num_threads(workers)
            with assert_raises(contains="mapped index 778: vmap failed at mapped index 270: negative -77890"):
                _ = sparse_map[_reject_negative](x)
            var a = sparse_map[integer.abs](x)
            assert_equal(a.stored_count(), 150000)
            assert_equal(a[778, 270], 77890)
            assert_equal(x[778, 270], -77890)
    finally:
        set_num_threads(old)


def test_scalar_prefix_before_and_after_first_prune() raises:
    # Exercise a gap in the first block and a fill fetched in advance.
    # The first pruned entry can precede or follow the majority threshold.
    var n = 65_536
    var old = get_num_threads()
    try:
        for workers in [1, 4]:
            set_num_threads(workers)
            for gap in [5, 20_000]:
                var indices = List[Int](capacity=n)
                for i in range(n):
                    indices.append(i + Int(i >= gap))
                for keep in [24_000, 52_000, n]:
                    var values = List[Float](capacity=n)
                    for i in range(n):
                        values.append(Float(-2 if i < keep else -1))
                    values[n - 1] = Float(-3)
                    var x = SparseBatch[Float](shape=[n + 1], fill=Float(1), indices=indices, values=values)
                    var y = sparse_map[float.abs](x)
                    assert_equal(y.stored_count(), min(n, keep + 1))
                    assert_equal(y[gap], Float(1))
                    assert_equal(y[gap + 1], Float(2))
                    assert_equal(y[keep], Float(2) if keep < n else Float(3))
                    if keep < n:
                        assert_equal(y[keep + 1], Float(1))
                    assert_equal(y[n], Float(3))
                    assert_equal(x[n], Float(-3))
    finally:
        set_num_threads(old)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
