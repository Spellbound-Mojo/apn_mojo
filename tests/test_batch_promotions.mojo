"""Check the result types chosen by actual public arithmetic expressions."""

from std.testing import TestSuite, assert_equal, assert_raises, assert_true
from apn_mojo import (
    Batch, Integer, Rational, Float, Complex, Ball, ComplexBall,
    ArithmeticContext, FloatFormat, ComplexContext, BallContext,
    batch, ball, complex_ball, sum_sequential, sum_tree, dot_sequential,
)


def _check_pair[
    A: ImplicitlyCopyable & Deinitable,
    B: ImplicitlyCopyable & Deinitable,
    Sum: ImplicitlyCopyable & Deinitable,
    Quotient: ImplicitlyCopyable & Deinitable,
](a: Batch[A], b: Batch[B]) raises:
    var added = a + b
    var subtracted = a - b
    var multiplied = a * b
    var divided = a / b
    comptime assert type_of(added) == Batch[Sum]
    comptime assert type_of(subtracted) == Batch[Sum]
    comptime assert type_of(multiplied) == Batch[Sum]
    comptime assert type_of(divided) == Batch[Quotient]
    comptime assert type_of(batch.dot(a, b)) == Sum
    assert_equal(added.shape(), [2, 2])
    assert_equal(subtracted.shape(), [2, 2])
    assert_equal(multiplied.shape(), [2, 2])
    assert_equal(divided.shape(), [2, 2])


def test_batch_operators_and_dot_choose_result_families() raises:
    var integers = Batch[Integer]([2, 3]).reshape([2, 1])
    var rationals = Batch[Rational]([Rational(2), Rational(3)]).reshape([2, 1])
    var floats = Batch[Float]([Float(2), Float(3)]).reshape([2, 1])
    var complex = Batch[Complex]([Complex(2), Complex(3)]).reshape([2, 1])
    _check_pair[Integer, Integer, Integer, Rational](integers, integers.transpose())
    _check_pair[Rational, Rational, Rational, Rational](rationals, rationals.transpose())
    _check_pair[Float, Float, Float, Float](floats, floats.transpose())
    _check_pair[Complex, Complex, Complex, Complex](complex, complex.transpose())
    _check_pair[Integer, Rational, Rational, Rational](integers, rationals.transpose())
    _check_pair[Rational, Integer, Rational, Rational](rationals, integers.transpose())
    _check_pair[Integer, Float, Float, Float](integers, floats.transpose())
    _check_pair[Float, Integer, Float, Float](floats, integers.transpose())
    _check_pair[Integer, Complex, Complex, Complex](integers, complex.transpose())
    _check_pair[Complex, Integer, Complex, Complex](complex, integers.transpose())
    _check_pair[Rational, Float, Float, Float](rationals, floats.transpose())
    _check_pair[Float, Rational, Float, Float](floats, rationals.transpose())
    _check_pair[Rational, Complex, Complex, Complex](rationals, complex.transpose())
    _check_pair[Complex, Rational, Complex, Complex](complex, rationals.transpose())
    _check_pair[Float, Complex, Complex, Complex](floats, complex.transpose())
    _check_pair[Complex, Float, Complex, Complex](complex, floats.transpose())


def test_mapped_and_context_promotions() raises:
    var i = Batch[Integer]([1])
    var q = Batch[Rational]([Rational(1, 3)])
    var c = ArithmeticContext(format=FloatFormat(3))
    var quotient = batch.divide(i, 3)
    var rounded = batch.divide(i, 3, context=c)
    var root = batch.sqrt(i, context=c)
    var z = batch.add(Complex(1, 1), q, context=ComplexContext(c))
    comptime assert type_of(quotient) == Batch[Rational]
    comptime assert type_of(rounded) == Batch[Float]
    comptime assert type_of(root) == Batch[Float]
    comptime assert type_of(z) == Batch[Complex]
    assert_equal(quotient[0], q[0])
    assert_equal(rounded[0], Float(Rational(5, 16)))
    assert_equal(root[0], Float(1))
    assert_equal(z[0], Complex(Float("1.25"), Float(1)))
    with assert_raises(contains="requires a Complex operand"):
        _ = batch.add(i, q, context=ComplexContext(c))

    var bc = BallContext(24)
    var enclosed = batch.divide(i, 3, context=bc)
    var shifted = batch.add(enclosed, i)
    var w = Batch[ComplexBall]([ComplexBall(1, 2)])
    var doubled = batch.add(w, w, context=bc)
    comptime assert type_of(enclosed) == Batch[Ball]
    comptime assert type_of(shifted) == Batch[Ball]
    comptime assert type_of(doubled) == Batch[ComplexBall]
    assert_true(ball.contains(enclosed[0], q[0]))
    assert_true(ball.contains(shifted[0], Rational(4, 3)))
    assert_true(complex_ball.contains(doubled[0], ComplexBall(2, 4)))


def test_reduction_promotions_and_rounding_boundaries() raises:
    var i = Batch[Integer]([3, 1, -3])
    var q = Batch[Rational]([Rational(1, 3), Rational(1, 3), Rational(1, 3)])
    var total = batch.sum(i)
    var exact = batch.sum(q)
    comptime assert type_of(total) == Integer
    comptime assert type_of(exact) == Rational
    assert_equal(total, Integer(1))
    assert_equal(exact, Rational(1))
    assert_equal(batch.sum(i, axis=0).item(), total)
    assert_equal(batch.prod(q, axis=0).item(), Rational(1, 27))
    assert_equal(sum_tree(q), exact)
    assert_equal(batch.dot(i, q), Rational(1, 3))
    assert_equal(dot_sequential(q, i), Rational(1, 3))

    # At three bits 8 + 1 rounds back to 8. An exact sum keeps the unit.
    var c = ArithmeticContext(format=FloatFormat(3))
    var f = Batch[Float]([Float(8), Float(1), Float(-8)])
    var z = Batch[Complex]([Complex(8, 8), Complex(1, 1), Complex(-8, -8)])
    var ones = Batch[Integer]([1, 1, 1])
    assert_equal(sum_sequential(f), Float(1))
    assert_equal(sum_tree(z), Complex(1, 1))
    assert_equal(batch.sum(f, context=c), Float(1))
    assert_equal(sum_sequential(f, context=c), Float(0))
    assert_equal(batch.dot(ones, f, context=c), Float(1))
    assert_equal(dot_sequential(ones, f, context=c), Float(0))
    assert_equal(batch.sum(z, context=ComplexContext(c)), Complex(1, 1))
    assert_equal(sum_tree(z, context=c), Complex(0))
    assert_equal(batch.vdot(z, ones, context=c), Complex(1, -1))


def test_native_and_wide_literal_results_preserve_exactness() raises:
    var integers = Batch[Integer]([1, 2])
    var unsigned = integers + UInt64.max
    var literal = 340282366920938463463374607431768211456 + integers
    var quotient = integers / 2
    var real = Float64(0.5) + integers
    var complex = integers + Complex(0, 1)
    comptime assert type_of(unsigned) == Batch[Integer]
    comptime assert type_of(literal) == Batch[Integer]
    comptime assert type_of(quotient) == Batch[Rational]
    comptime assert type_of(real) == Batch[Float]
    comptime assert type_of(complex) == Batch[Complex]
    assert_equal(unsigned[0], Integer(1) << 64)
    assert_equal(literal[1], (Integer(1) << 128) + 2)
    assert_equal(quotient[0], Rational(1, 2))
    assert_equal(real[0], Float(Rational(3, 2)))
    assert_equal(complex[0], Complex(1, 1))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
