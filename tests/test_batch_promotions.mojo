"""Check the result types chosen by actual public arithmetic expressions."""

from std.testing import TestSuite, assert_equal, assert_raises, assert_true
from apn_mojo import (
    Batch, Mask, Integer, Rational, Float, Complex, Ball, ComplexBall,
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

    # The same operands as vectors, including a singleton at a nonzero offset.
    var x = a.reshape([2])
    var y = b.reshape([2])
    assert_equal((x + y[1:]).to_json(), added.at(1, 1).to_json())
    assert_equal((x[1:] - y).to_json(), subtracted.at(0, 1).to_json())
    assert_equal((x * y[:1]).to_json(), multiplied.at(1, 0).to_json())
    assert_equal((x[:1] / y).to_json(), divided.at(0, 0).to_json())
    assert_equal((x[:1] == y).to_list(), [True, False])
    assert_equal((x != y[1:]).to_list(), [True, False])
    assert_equal((x[:0] + y[:1]).shape(), [0])
    assert_equal((x[:1] / y[:0]).shape(), [0])
    assert_equal((x[:1] == y[:0]).shape(), [0])
    assert_equal((x[:0] != y[:1]).shape(), [0])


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


def test_singleton_order_and_precision() raises:
    var c = ArithmeticContext(format=FloatFormat(256))
    var x = Batch[Float]([Float(3, context=c), Float(2), Float(1)])[::-1]
    var two = Batch[Rational]([Rational(2)])
    assert_equal((x < two).to_list(), [True, False, False])
    assert_equal((two <= x).to_list(), [False, True, True])
    assert_equal((x > two).to_list(), [False, False, True])
    assert_equal((two >= x).to_list(), [True, True, False])
    var one = Batch[Float]([Float(1, context=ArithmeticContext(format=FloatFormat(160)))])
    var difference = one - x
    for i in range(len(x)):
        assert_equal(difference[i].to_json(), (one[0] - x[i]).to_json())
    var snapshot = x
    x *= one
    assert_equal(x.to_json(), snapshot.to_json())
    var narrow = ArithmeticContext(format=FloatFormat(24, emin=-50, emax=50))
    var incompatible = Batch[Float]([Float(1, context=narrow), Float(1)])[::-1]
    with assert_raises(contains="element 1"):
        _ = incompatible + one


def test_vector_updates_keep_the_destination() raises:
    var values = Batch[Integer]([2, 4, 6])[::-1]
    var snapshot = values
    values -= values[1:2]
    assert_equal(values.to_list(), [Integer(2), Integer(0), Integer(-2)])
    assert_equal(snapshot.to_list(), [Integer(6), Integer(4), Integer(2)])
    var ratios = snapshot / 1
    ratios /= snapshot[1:2]
    assert_equal(ratios.to_list(), [Rational(3, 2), Rational(1), Rational(1, 2)])
    var saved = ratios.to_json()
    with assert_raises(contains="element 0"):
        ratios /= values[1:2]
    assert_equal(ratios.to_json(), saved)
    with assert_raises(contains="element 1"):
        _ = snapshot[:1] / values
    var z = Batch[Complex]([Complex(1, 2), Complex(3, 4)])
    z += Batch[Float]([Float(2)])
    assert_equal(z.to_list(), [Complex(3, 2), Complex(5, 4)])
    var empty = ratios[:0]
    empty /= values[1:2]
    assert_equal(empty.shape(), [0])
    var single = values[:1]
    for rhs in [values, values[:0]]:
        with assert_raises(contains="cannot expand the destination"):
            single += rhs
        assert_equal(single.to_list(), [Integer(2)])


def test_vector_length_checks_outside_broadcasting() raises:
    var x = Batch[Integer]([2, 3, 4])
    var y = x[:1]
    with assert_raises():
        _ = x + x[:2]
    with assert_raises():
        _ = x[:0] == x
    with assert_raises():
        _ = batch.dot(x, y)
    with assert_raises():
        _ = x[Mask([True])]
    with assert_raises():
        x[x > 1] = y
    with assert_raises():
        _ = x // y
    with assert_raises():
        _ = y % x
    with assert_raises():
        _ = x ** y
    with assert_raises():
        _ = x & y
    with assert_raises():
        x <<= y
    assert_equal(x.to_list(), [Integer(2), Integer(3), Integer(4)])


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


def test_ordered_empty_lanes_and_singleton_zero_signs() raises:
    var f = Batch[Float](List[Float](), shape=[2, 0])
    f._real_format = FloatFormat(23)
    var z = Batch[Complex](List[Complex](), shape=[2, 0])
    z._real_format = FloatFormat(23)
    z._imag_format = FloatFormat(37)
    for j in range(2):
        assert_equal(sum_sequential(f, axis=1)[j].to_json(), sum_sequential(f).to_json())
        assert_equal(sum_tree(z, axis=1)[j].to_json(), sum_tree(z).to_json())
    assert_equal(sum_tree(f, axis=1)[0].format(), FloatFormat(23))
    assert_equal(sum_sequential(z, axis=1)[0].real_format(), FloatFormat(23))
    assert_equal(sum_sequential(z, axis=1)[0].imag_format(), FloatFormat(37))
    var negative = Float.zero(negative=True)
    var row = Batch[Float]([Float(1), negative])[::-1].reshape([2, 1])
    assert_true(sum_tree(row, axis=1)[0].signbit())
    assert_true(not sum_sequential(row, axis=1)[0].signbit())
    var pair = Batch[Complex]([Complex(_real=negative, _imag=negative)])
    assert_equal(sum_tree(pair, axis=0).item().to_json(), pair[0].to_json())


def test_ordered_dot_uses_each_view_in_logical_order() raises:
    var i = Batch[Integer]([1, 2, 3, 4, 5, 6]).reshape([2, 3]).transpose()
    var q = Batch[Rational]([Rational(j, 3) for j in range(12)])[::-2]
    var f = Batch[Float]([Float(j) for j in range(12)]).reshape([3, 4]).slice(1, step=-2)
    var z = Batch[Complex]([Complex(j, 1 - j) for j in range(6)]).reshape([2, 3]).transpose()
    var packed = Batch[Integer](i.to_list())
    assert_equal(batch.dot(i, i), batch.dot(packed, packed))
    assert_equal(dot_sequential(i, i), batch.dot(packed, packed))
    assert_equal(dot_sequential(q, i), batch.dot(Batch[Rational](q.to_list()), packed))
    assert_equal(dot_sequential(i, f), dot_sequential(packed, Batch[Float](f.to_list())))
    assert_equal(dot_sequential(z, f), dot_sequential(Batch[Complex](z.to_list()), Batch[Float](f.to_list())))
    with assert_raises(contains="lengths 6 and 4"):
        _ = dot_sequential(f, i.slice(0, stop=2))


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
