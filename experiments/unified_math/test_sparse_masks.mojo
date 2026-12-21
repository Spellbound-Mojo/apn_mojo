"""Storage and lifting of Boolean outputs without dense materialization."""

from std.testing import TestSuite, assert_equal, assert_raises, assert_true
from apn_mojo import (
    ArithmeticContext, Complex, Float, Integer, Mask, SparseBatch, SparseMask,
    get_num_threads, set_num_threads, sparse_map,
)


def _positive(value: Integer) raises -> Bool:
    return value > 0


def _valid(value: Float, *, context: Optional[ArithmeticContext] = None) raises -> Bool:
    if not value.is_finite() and context:
        raise Error("nonfinite")
    return value.is_finite()


def test_exception_positions_and_inverse() raises:
    var dense = Mask([False, True, True, False, True, True], shape=[2, 3])
    for fill in [True, False]:
        var mask = SparseMask.from_dense(dense, fill=fill)
        assert_equal(mask.stored_count(), 2 if fill else 4)
        assert_equal(mask.fill_value().value(), fill)
        assert_equal(mask.count(), 4)
        assert_true(mask.any() and not mask.all())
        assert_true(mask[-1] and not mask[1, 0])
        var restored = mask.to_dense(max_elements=6)
        assert_equal(restored.shape(), dense.shape())
        var flipped = ~mask
        assert_equal(flipped.indices(), mask.indices())
        for i in range(len(dense)):
            assert_equal(restored[i], dense[i])
            assert_equal(flipped[i], not dense[i])
    with assert_raises(contains="increasing"):
        _ = SparseMask(shape=[4], fill=False, indices=[1, 1])
    with assert_raises(contains="outside"):
        _ = SparseMask(shape=[4], fill=True, indices=[4])


def test_predicate_fill_and_shape() raises:
    var huge = SparseBatch[Integer](shape=[1000000, 1000000], fill=Integer(1),
        indices=[0, 7, 999999999999], values=[Integer(2), Integer(-2), Integer(0)])
    var positive = sparse_map[_positive](huge)
    assert_equal(positive.indices(), [7, 999999999999])
    assert_equal(positive.count(), 999999999998)
    assert_true(positive[0, 0] and not positive[-1])
    with assert_raises(contains="max_elements"):
        _ = positive.to_dense(max_elements=1024)
    var scalar = SparseBatch[Float](shape=[], fill=Float.zero(negative=True))
    assert_true(scalar.signbit()[()] and scalar.is_zero().to_dense()[()])
    var empty = sparse_map[_valid](SparseBatch[Float](shape=[3, 0], fill=Float.nan()), context=ArithmeticContext())
    assert_true(not empty.fill_value() and empty.all() and not empty.any())
    assert_equal(empty.to_dense().shape(), [3, 0])
    var full = SparseBatch[Float](shape=[2], fill=Float.nan(), indices=[0, 1], values=[Float(0), Float(1)])
    assert_true(sparse_map[_valid](full, context=ArithmeticContext()).all())


def test_predicate_family_and_logical_errors() raises:
    var xs = SparseBatch[Float](shape=[2, 3], fill=Float.infinity(),
        indices=[0, 1, 2, 4], values=[Float(-1), Float(0), Float(2), Float.nan()])
    assert_equal(xs.is_finite().indices(), [0, 1, 2])
    assert_equal(xs.is_nan().indices(), [4])
    assert_equal(xs.is_infinite().indices(), [0, 1, 2, 4])
    assert_equal(xs.signbit().indices(), [0])
    var complex_values = SparseBatch[Complex](shape=[2], fill=Complex(0, 0), indices=[1], values=[Complex(1, 0)])
    assert_true(complex_values.is_finite().all() and complex_values.is_zero()[0])
    assert_true(not complex_values.is_infinite().any() and not complex_values.is_nan().any())
    with assert_raises(contains="mapped index 1: vmap failed at mapped index 0: nonfinite"):
        _ = sparse_map[_valid](xs, context=ArithmeticContext())


def test_parallel_predicate() raises:
    var positions = List[Int]()
    var values = List[Integer]()
    for i in range(5000):
        positions.append(i * 2)
        values.append(Integer(1 if i % 2 else -1))
    var xs = SparseBatch[Integer](shape=[100, 100], fill=Integer(0), indices=positions, values=values)
    var old = get_num_threads()
    try:
        for workers in [1, 4]:
            set_num_threads(workers)
            var positive = sparse_map[_positive](xs)
            assert_equal(positive.stored_count(), 2500)
            for i in range(10000):
                assert_equal(positive[i], i % 4 == 2)
    finally:
        set_num_threads(old)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
