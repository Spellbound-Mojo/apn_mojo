"""One sparse input in a scalar expression. Exercise every additional catalog name."""

from std.testing import TestSuite, assert_equal, assert_raises, assert_true
import apn_mojo as math
from apn_mojo import (
    ArithmeticContext, Ball, BallContext, Complex, ComplexBall, Float, FloatFormat,
    Integer, Rational, SparseBatch, batch, get_num_threads, set_num_threads,
)
from apn_mojo.common._traits import _BatchElement


def _check[T: _BatchElement & ImplicitlyCopyable & Deinitable, //](
    actual: SparseBatch[T], fill: T, entry: T,
) raises:
    assert_equal(actual.shape(), [2, 2])
    assert_true(actual.fill_value().value().same_representation(fill))
    for i in range(4):
        assert_true(actual[i].same_representation(entry if i == 2 else fill))
    assert_equal(actual.stored_count(), Int(not entry.same_representation(fill)))


def test_exact_and_rounded_arithmetic() raises:
    var x = SparseBatch[Integer](shape=[2, 2], fill=Integer(2), indices=[2], values=[Integer(3)])
    _check(math.add(x, 2), Integer(4), Integer(5))
    _check(math.subtract(5, x), Integer(3), Integer(2))
    _check(math.multiply(x, 0), Integer(0), Integer(0))
    _check(math.divide(5, x), Rational(5, 2), Rational(5, 3))
    _check(math.reciprocal(x), Rational(1, 2), Rational(1, 3))
    _check(math.minimum(x, 2), Integer(2), Integer(2))
    _check(math.maximum(3, x), Integer(3), Integer(3))
    _check(math.clip(x, 1, 2), Integer(2), Integer(2))
    _check(math.clip(5, 1, x), Integer(2), Integer(3))
    _check(math.comb(5, x), Integer(10), Integer(10))
    _check(math.comb(x, 2, repetition=True), Integer(3), Integer(6))
    var big = math.add(18446744073709551617, x)
    assert_equal(big[2], Integer(18446744073709551620))
    _check(batch.subtract(x, Rational(1, 2)), Rational(3, 2), Rational(5, 2))
    var c = ArithmeticContext(format=FloatFormat(79))
    _check(batch.divide(x, 2, context=c), Float(1, context=c), Float("1.5", context=c))
    _check(math.add(1, x, context=c), Float(3, context=c), Float(4, context=c))
    _check(math.clip(1, x, 4, context=c), Float(2, context=c), Float(3, context=c))
    _check(math.minimum(3, x, context=c), Float(2, context=c), Float(3, context=c))
    _check(math.reciprocal(x, context=c), Float("0.5", context=c), Float(Rational(1, 3), context=c))
    _check(math.pow_int(2, x, context=c), Float(4, context=c), Float(8, context=c))


def test_outputs_and_controls() raises:
    var a = Float("0.25")
    var b = Float("0.75")
    var x = SparseBatch[Float](shape=[2, 2], fill=a, indices=[2], values=[b])
    _check(math.abs(x), a, b)
    _check(math.floor(x), Integer(0), Integer(0))
    _check(math.ceil(x), Integer(1), Integer(1))
    _check(math.trunc(x), Integer(0), Integer(0))
    _check(math.round(x), Integer(0), Integer(1))
    _check(math.rootn(x, 3), math.rootn(a, 3), math.rootn(b, 3))
    _check(math.lambertw(x, k=0), math.lambertw(a), math.lambertw(b))
    var z = Complex(1, 2)
    var w = Complex(0, 1)
    var zs = SparseBatch[Complex](shape=[2, 2], fill=z, indices=[2], values=[w])
    _check(math.real(zs), math.real(z), math.real(w))
    _check(math.imag(zs), math.imag(z), math.imag(w))
    _check(math.angle(zs), math.angle(z), math.angle(w))
    _check(math.conjugate(zs), math.conjugate(z), math.conjugate(w))
    _check(math.subtract(z, zs), math.subtract(z, z), math.subtract(z, w))
    var balls = SparseBatch[Ball](shape=[2, 2], fill=Ball(1), indices=[2], values=[Ball(2)])
    var ctx = BallContext(89)
    _check(math.multiply(2, balls, context=ctx), math.multiply(2, Ball(1), context=ctx),
           math.multiply(2, Ball(2), context=ctx))
    _check(math.add(balls, 1), math.add(Ball(1), 1), math.add(Ball(2), 1))


def test_noncommutative_functions_and_specials() raises:
    var a = Float("0.25")
    var b = Float("0.5")
    var t = Float(2)
    var x = SparseBatch[Float](shape=[2, 2], fill=a, indices=[2], values=[b])
    _check(math.atan2(t, x), math.atan2(t, a), math.atan2(t, b))
    _check(math.atan2(x, t), math.atan2(a, t), math.atan2(b, t))
    _check(math.pow(t, x), math.pow(t, a), math.pow(t, b))
    _check(math.logaddexp(x, t), math.logaddexp(a, t), math.logaddexp(b, t))
    _check(math.xlogy(x, t), math.xlogy(a, t), math.xlogy(b, t))
    _check(math.xlog1py(x, t), math.xlog1py(a, t), math.xlog1py(b, t))
    _check(math.rel_entr(x, t), math.rel_entr(a, t), math.rel_entr(b, t))
    _check(math.kl_div(x, t), math.kl_div(a, t), math.kl_div(b, t))
    _check(math.beta(t, x), math.beta(t, a), math.beta(t, b))
    _check(math.betaln(x, t), math.betaln(a, t), math.betaln(b, t))
    _check(math.poch(x, t), math.poch(a, t), math.poch(b, t))
    _check(math.zeta(x), math.zeta(a), math.zeta(b))
    _check(math.zeta(t, x), math.zeta(t, a), math.zeta(t, b))
    _check(math.polygamma(1, x), math.polygamma(1, a), math.polygamma(1, b))
    _check(math.gammainc(t, x), math.gammainc(t, a), math.gammainc(t, b))
    _check(math.gammaincc(t, x), math.gammaincc(t, a), math.gammaincc(t, b))
    _check(math.hyp1f1(a, t, x), math.hyp1f1(a, t, a), math.hyp1f1(a, t, b))
    _check(math.betainc(x, t, a), math.betainc(a, t, a), math.betainc(b, t, a))
    _check(math.hyp2f1(x, b, t, a), math.hyp2f1(a, b, t, a), math.hyp2f1(b, b, t, a))
    _check(math.hyp2f1(a, x, t, b), math.hyp2f1(a, a, t, b), math.hyp2f1(a, b, t, b))
    _check(math.hyp2f1(a, b, x, a), math.hyp2f1(a, b, a, a), math.hyp2f1(a, b, b, a))
    _check(math.hyp2f1(a, b, t, x), math.hyp2f1(a, b, t, a), math.hyp2f1(a, b, t, b))


def test_implicit_errors_and_unused_fills() raises:
    var x = SparseBatch[Integer](shape=[2, 2], fill=Integer(0), indices=[0, 1, 2],
                               values=[Integer(1), Integer(2), Integer(3)])
    with assert_raises(contains="mapped index 1: vmap failed at mapped index 1"):
        _ = math.divide(1, x)
    var empty = SparseBatch[Integer](shape=[0, 7], fill=Integer(0))
    assert_equal(math.divide(1, empty).shape(), [0, 7])
    var scalar = SparseBatch[Integer](shape=[], fill=Integer(0), indices=[0], values=[Integer(2)])
    var result = math.divide(1, scalar)
    assert_true(not result.fill_value())
    assert_equal(result[()], Rational(1, 2))
    var huge = SparseBatch[Integer](shape=[1000000, 1000000], fill=Integer(2))
    assert_equal(math.subtract(7, huge)[-1], Integer(5))
    var zeros = SparseBatch[Float](shape=[2], fill=Float(0), indices=[0], values=[Float.zero(negative=True)])
    var scaled = math.multiply(zeros, -1)
    assert_equal(scaled.stored_count(), 1)
    assert_true(not scaled[0].signbit() and scaled[1].signbit())


def test_parallel_scalar_binding() raises:
    var positions = List[Int]()
    var values = List[Integer]()
    for i in range(5000):
        positions.append(2 * i)
        values.append(Integer(i + 1))
    var x = SparseBatch[Integer](shape=[100, 100], fill=Integer(0), indices=positions, values=values)
    var old = get_num_threads()
    try:
        for workers in [1, 4]:
            set_num_threads(workers)
            var actual = math.subtract(100, x)
            assert_equal(actual.stored_count(), 5000)
            for i in range(len(x)):
                assert_equal(actual[i], Integer(100) - x[i])
            with assert_raises(contains="mapped index 0: vmap failed at mapped index 1"):
                _ = math.divide(1, x)
    finally:
        set_num_threads(old)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
