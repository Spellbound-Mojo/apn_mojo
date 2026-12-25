"""Exercise the optional adapter against the published Numax package."""

from std.testing import TestSuite, assert_equal, assert_raises, assert_true
from apn_mojo import Ball, Batch, Float, Integer, Rational, RoundingMode
from apn_numax import to_numax


def test_transpose_and_independent_storage() raises:
    var x = Batch[Integer]([1, 2, 3, 4, 5, 6]).reshape([2, 3])
    var a = to_numax[DType.float64, 2](x.transpose())
    assert_equal(a.dim[0](), 3)
    assert_equal(a.dim[1](), 2)
    x[0, 0] = 99
    assert_equal(a.to_host(), [Float64(1), 4, 2, 5, 3, 6])
    var doubled = a + a
    assert_equal(doubled.to_host(), [Float64(2), 8, 4, 10, 6, 12])
    var fixed = a^.as_static[3, 2]()
    fixed.copy_from_host([Float64(10), 11, 12, 13, 14, 15])
    assert_equal(fixed.to_host()[0], Float64(10))
    assert_equal(x[0, 0], Integer(99))


def test_scalar_empty_and_reversed() raises:
    var scalar = to_numax[DType.int32, 0](Batch[Integer](Integer(2)))
    assert_equal(scalar.to_host(), [Int32(2)])
    var xs = Batch[Integer]([1, 2, 3])
    var empty = to_numax[DType.int64, 2](xs[:0].reshape([2, 0]))
    assert_equal(empty.dim[0](), 2)
    assert_equal(empty.dim[1](), 0)
    assert_equal(len(empty.to_host()), 0)
    var reversed = to_numax[DType.int64, 1](xs[::-1])
    assert_equal(reversed.to_host(), [Int64(3), 2, 1])


def test_rounding_and_midpoints() raises:
    var xs = Batch[Rational]([Rational(1, 3)])
    var up = to_numax[DType.float64, 1](xs, rounding=RoundingMode.toward_positive)
    assert_true(up.to_host()[0] > Float64(1) / 3)
    var fs = Batch[Float]([Float("0.125")])
    assert_equal(to_numax[DType.float32, 1](fs).to_host(), [Float32(0.125)])
    var balls = Batch[Ball]([Ball(3, Rational(1, 8))])
    assert_equal(to_numax[DType.float64, 1](balls).to_host(), [Float64(3)])


def test_invalid_rank_and_integer_destinations() raises:
    var xs = Batch[Integer]([300])
    with assert_raises(contains="expected rank 2, got 1"):
        _ = to_numax[DType.int8, 2](xs)
    with assert_raises():
        _ = to_numax[DType.int8, 1](xs)
    with assert_raises():
        _ = to_numax[DType.int64, 1](Batch[Rational]([Rational(1, 2)]))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
