"""Boundaries of the unified namespace, including implicit rank-zero conversions."""

from std.testing import TestSuite, assert_equal, assert_raises, assert_true
from apn_mojo import (
    ArithmeticContext, Ball, Batch, Complex, ComplexBall, Float, FloatFormat,
    Integer, Rational, SparseBatch, add, atan2, batch, clip, cos, exp, float, pow_int, reciprocal, sin,
    sin_cos, vmap,
)


def test_scalar_results_require_no_type_hints() raises:
    var c = ArithmeticContext(format=FloatFormat.binary64())
    var x = Float(2, context=c)
    var literal = sin(1, context=c)
    var r = reciprocal(x)
    var exact = reciprocal(Integer(2))
    var rounded = reciprocal(Integer(2), context=c)
    var angle = atan2(1, 2, context=c)
    var total = add(1, 2)
    comptime assert type_of(literal) == Float
    comptime assert type_of(r) == Float
    comptime assert type_of(exact) == Rational
    comptime assert type_of(rounded) == Float
    comptime assert type_of(angle) == Float
    comptime assert type_of(total) == Integer
    assert_equal(literal, float.sin(Integer(1), context=c))
    assert_equal(angle, float.atan2(Integer(1), Integer(2), context=c))
    assert_equal(total, Integer(3))
    assert_equal(exact, Rational(1, 2))
    assert_equal(r, rounded)
    with assert_raises():
        _ = sin(Integer(1))


def test_operand_keywords_are_shared_across_storage_types() raises:
    var c = ArithmeticContext(format=FloatFormat.binary64())
    var x = Float(2, context=c)
    var dense = Batch[Float]([x])
    var sparse = SparseBatch[Float](shape=[3], fill=x)
    var expected = sin(value=x, context=c)
    assert_equal(sin(value=dense, context=c)[0], expected)
    assert_equal(sin(value=sparse, context=c)[1], expected)
    assert_equal(batch.sin(value=dense, context=c)[0], expected)
    assert_equal(batch.sin(value=sparse, context=c)[2], expected)
    var total = add(left=x, right=x, context=c)
    assert_equal(add(left=dense, right=x, context=c)[0], total)
    assert_equal(add(left=x, right=sparse, context=c)[0], total)
    assert_equal(batch.add(left=sparse, right=x, context=c)[1], total)
    assert_equal(clip(value=dense, a_min=x, a_max=total)[0], x)
    assert_equal(batch.clip(value=sparse, a_min=x, a_max=total)[0], x)
    assert_equal(pow_int(value=sparse, exponent=Integer(2), context=c)[0], total)


def test_one_expression_across_ranks() raises:
    var p = Float("0.125")
    var q = Float("-0.75")
    var xs = Batch[Float]([p, q]).reshape([2, 1])
    var ys = Batch[Float]([p, q, p])
    var zs = Batch[Float](q)
    var result = sin(xs) * cos(ys) + exp(zs)
    assert_equal(result.shape(), [2, 3])
    for i in range(2):
        for j in range(3):
            var expected = sin(xs[i, 0]) * cos(ys[j]) + exp(q)
            assert_equal(result[i, j].to_json(), expected.to_json())
    var scalar_batch = sin(zs)
    comptime assert type_of(scalar_batch) == Batch[Float]
    assert_equal(scalar_batch.shape(), [])
    assert_equal(scalar_batch.item().to_json(), sin(q).to_json())
    assert_equal(sin(Batch[Float]().reshape([2, 0, 3])).shape(), [2, 0, 3])


def test_direct_import_and_explicit_mapping() raises:
    var n = Float.zero(negative=True)
    var x = Float("0.75")
    var xs = Batch[Float]([x, n, x, x])
    var explicit = vmap[float.sin]()(xs)
    var values = sin(xs)
    assert_true(values[1].signbit())
    for i in range(4):
        assert_equal(values[i].to_json(), explicit[i].to_json())
    var view = xs.reshape([2, 2]).transpose()
    var s, c = sin_cos(view)
    assert_equal(s.shape(), view.shape())
    assert_equal(c.shape(), view.shape())
    assert_true(s[1, 0].signbit())
    assert_equal(c[1, 0], Float(1))
    var strided = xs[::-2]
    assert_equal(sin(strided)[1].to_json(), sin(n).to_json())


def test_scalar_families_and_exact_input_context() raises:
    var c = ArithmeticContext(format=FloatFormat(87))
    var q = Rational(1, 7)
    var output = sin(Batch[Rational]([q]), context=c)
    comptime assert type_of(output) == Batch[Float]
    assert_equal(output[0].to_json(), sin(q, context=c).to_json())
    assert_equal(output[0].precision(), 87)
    var z = Complex(1, 2)
    var b = Ball(1, q)
    var w = ComplexBall(z)
    assert_equal(sin(Batch[Complex]([z]))[0].to_json(), sin(z).to_json())
    assert_equal(sin(Batch[Ball]([b]))[0].to_json(), sin(b).to_json())
    assert_equal(sin(Batch[ComplexBall]([w]))[0].to_json(), sin(w).to_json())


def test_failure_coordinates_survive_dispatch() raises:
    var c = ArithmeticContext(trap_invalid=True)
    var n = Float(0)
    var inf = Float.infinity()
    var xs = Batch[Float]([n, inf, inf, n]).reshape([2, 2])
    comptime message = "mapped index 0: vmap failed at mapped index 1"
    with assert_raises(contains=message):
        _ = sin(xs, context=c)
    with assert_raises(contains=message):
        _ = batch.sin(xs, context=c)
    with assert_raises(contains="Cannot broadcast shapes"):
        _ = atan2(xs, Batch[Float]([n, n, n]))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
