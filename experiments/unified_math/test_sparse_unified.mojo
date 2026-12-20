"""Scalar, dense and sparse results selected by the actual argument type."""

from std.testing import TestSuite, assert_equal, assert_raises, assert_true
import apn_mojo as math
from apn_mojo import (
    ArithmeticContext, Ball, Batch, Complex, ComplexBall, Float, FloatFormat,
    Integer, Rational, SparseBatch, batch, cos, exp, float, sin, sparse_map,
)


def test_storage_and_exact_promotion() raises:
    var q = Rational(1, 7)
    var c = ArithmeticContext(format=FloatFormat(93))
    var xs = SparseBatch[Rational](shape=[2, 3], fill=q, indices=[4], values=[Rational(1, 5)])
    var scalar = sin(q, context=c)
    var dense = sin(xs.to_dense(), context=c)
    var sparse = sin(xs, context=c)
    comptime assert type_of(scalar) == Float
    comptime assert type_of(dense) == Batch[Float]
    comptime assert type_of(sparse) == SparseBatch[Float]
    assert_equal(sparse.shape(), [2, 3])
    assert_equal(sparse.indices(), [4])
    assert_true(sparse.fill_value().value().same_representation(scalar))
    assert_equal(sparse[1, 1].precision(), 93)
    var explicit = sparse_map[float.sin](xs, context=c)
    var legacy = batch.sin(xs, context=c)
    for i in range(len(dense)):
        assert_true(sparse[i].same_representation(dense[i]))
        assert_true(sparse[i].same_representation(explicit[i]))
        assert_true(sparse[i].same_representation(legacy[i]))
    with assert_raises(contains="mapped index 0"):
        _ = sin(xs)
    var single = SparseBatch[Integer](shape=[], fill=1)
    var singleton = sin(single, context=c)
    comptime assert type_of(singleton) == SparseBatch[Float]
    assert_equal(singleton.shape(), [])
    assert_true(singleton[()].same_representation(sin(1, context=c)))


def test_chaining_and_fill_pruning() raises:
    var a = Float.zero()
    var b = Float.zero(negative=True)
    var x = SparseBatch[Float](
        shape=[1_000_000, 1_000_000], fill=a,
        indices=[0, 999_999_999_999], values=[b, Float(1)],
    )
    var y = sin(x)
    assert_true(y[0].signbit())
    assert_equal(y.stored_count(), 2)
    var z = cos(y)
    assert_equal(z.indices(), [999_999_999_999])
    assert_true(z.fill_value().value().same_representation(cos(sin(a))))
    var chained = sin(exp(x))
    assert_equal(chained.shape(), x.shape())
    assert_equal(chained.stored_count(), 1)
    assert_true(chained[123, 456].same_representation(sin(exp(a))))
    assert_true(chained[-1].same_representation(sin(exp(Float(1)))))


def test_complex_and_enclosure_dispatch() raises:
    var z = Complex(1, 2)
    var b = Ball(1, Rational(1, 7))
    var w = ComplexBall(z)
    var zs = sin(SparseBatch[Complex](shape=[3], fill=z))
    var bs = sin(SparseBatch[Ball](shape=[3], fill=b))
    var ws = sin(SparseBatch[ComplexBall](shape=[3], fill=w))
    comptime assert type_of(zs) == SparseBatch[Complex]
    comptime assert type_of(bs) == SparseBatch[Ball]
    comptime assert type_of(ws) == SparseBatch[ComplexBall]
    assert_true(zs[0].same_representation(sin(z)))
    assert_true(bs[1].same_representation(sin(b)))
    assert_true(ws[2].same_representation(sin(w)))
    assert_true(math.erf(bs)[1].same_representation(math.erf(sin(b))))


def test_traps_and_unused_fills() raises:
    var trap = ArithmeticContext(trap_invalid=True)
    var inf = Float.infinity()
    var x = SparseBatch[Float](shape=[2, 2], fill=inf, indices=[0], values=[Float(1)])
    comptime message = "mapped index 0: vmap failed at mapped index 1"
    with assert_raises(contains=message):
        _ = sin(x, context=trap)
    with assert_raises(contains=message):
        _ = sin(x.to_dense(), context=trap)
    var full = SparseBatch[Float](shape=[1], fill=inf, indices=[0], values=[Float(1)])
    var result = sin(full, context=trap)
    assert_true(not result.fill_value())
    assert_true(result[0].same_representation(sin(Float(1), context=trap)))
    var empty = sin(SparseBatch[Float](shape=[2, 0, 3], fill=inf), context=trap)
    assert_equal(empty.shape(), [2, 0, 3])
    assert_true(not empty.fill_value())


def _check(result: SparseBatch[Float], fill: Float, entry: Float) raises:
    assert_equal(result.shape(), [2, 2])
    assert_true(result.fill_value().value().same_representation(fill))
    assert_true(result[0, 0].same_representation(fill))
    assert_true(result[1, 0].same_representation(entry))


def test_rounded_unary_catalog() raises:
    var c = ArithmeticContext(format=FloatFormat.binary64())
    var a = Float("0.25", context=c)
    var b = Float("0.5", context=c)
    var x = SparseBatch[Float](shape=[2, 2], fill=a, indices=[2], values=[b])
    _check(math.sqrt(x), float.sqrt(a), float.sqrt(b))
    _check(math.exp(x), float.exp(a), float.exp(b))
    _check(math.expm1(x), float.expm1(a), float.expm1(b))
    _check(math.exp2(x), float.exp2(a), float.exp2(b))
    _check(math.log(x), float.log(a), float.log(b))
    _check(math.log1p(x), float.log1p(a), float.log1p(b))
    _check(math.log2(x), float.log2(a), float.log2(b))
    _check(math.log10(x), float.log10(a), float.log10(b))
    _check(math.sin(x), float.sin(a), float.sin(b))
    _check(math.cos(x), float.cos(a), float.cos(b))
    _check(math.tan(x), float.tan(a), float.tan(b))
    _check(math.atan(x), float.atan(a), float.atan(b))
    _check(math.asin(x), float.asin(a), float.asin(b))
    _check(math.acos(x), float.acos(a), float.acos(b))
    _check(math.sinh(x), float.sinh(a), float.sinh(b))
    _check(math.cosh(x), float.cosh(a), float.cosh(b))
    _check(math.tanh(x), float.tanh(a), float.tanh(b))
    _check(math.asinh(x), float.asinh(a), float.asinh(b))
    _check(math.atanh(x), float.atanh(a), float.atanh(b))
    _check(math.gamma(x), float.gamma(a), float.gamma(b))
    _check(math.gammaln(x), float.gammaln(a), float.gammaln(b))
    _check(math.digamma(x), float.digamma(a), float.digamma(b))
    _check(math.erf(x), float.erf(a), float.erf(b))
    _check(math.erfc(x), float.erfc(a), float.erfc(b))
    _check(math.erfi(x), float.erfi(a), float.erfi(b))
    _check(math.erfinv(x), float.erfinv(a), float.erfinv(b))
    _check(math.expi(x), float.expi(a), float.expi(b))
    _check(math.ndtr(x), float.ndtr(a), float.ndtr(b))
    _check(math.log_ndtr(x), float.log_ndtr(a), float.log_ndtr(b))
    _check(math.ndtri(x), float.ndtri(a), float.ndtri(b))
    a = Float("1.25", context=c)
    b = Float(2, context=c)
    x = SparseBatch[Float](shape=[2, 2], fill=a, indices=[2], values=[b])
    _check(math.acosh(x), float.acosh(a), float.acosh(b))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
