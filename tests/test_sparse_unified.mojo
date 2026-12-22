"""Scalar, dense and sparse results selected by the actual argument type."""

from std.testing import TestSuite, assert_equal, assert_raises, assert_true
import apn_mojo as math
from apn_mojo import (
    ArithmeticContext, Ball, BallContext, Batch, Complex, ComplexBall, Float, FloatFormat,
    Integer, Rational, SparseBatch, batch, cos, exp, float, get_num_threads, set_num_threads, sin, sparse_map,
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


def test_sparse_probability_fills_and_zero_weights() raises:
    var x = SparseBatch[Float](shape=[1000000], fill=Float(0), indices=[3], values=[Float(1)])
    var p = math.expit(x)
    assert_true(p.fill_value().value() == Rational(1, 2))
    assert_equal(p.indices(), [3])
    assert_equal(math.entr(x).stored_count(), 0)
    var y = SparseBatch[Float](shape=[1000000], fill=Float(-1), indices=[3], values=[Float(2)])
    var weighted = math.xlogy(x, y, context=ArithmeticContext(trap_invalid=True))
    assert_true(weighted.fill_value().value().is_zero())
    assert_equal(weighted.indices(), [3])
    assert_true(weighted[3] == float.log(Float(2)))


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
    _check(math.softplus(x), float.softplus(a), float.softplus(b))
    _check(math.expit(x), float.expit(a), float.expit(b))
    _check(math.log_expit(x), float.log_expit(a), float.log_expit(b))
    _check(math.logit(x), float.logit(a), float.logit(b))
    _check(math.entr(x), float.entr(a), float.entr(b))
    _check(math.ndtr(x), float.ndtr(a), float.ndtr(b))
    _check(math.log_ndtr(x), float.log_ndtr(a), float.log_ndtr(b))
    _check(math.ndtri(x), float.ndtri(a), float.ndtri(b))
    a = Float("1.25", context=c)
    b = Float(2, context=c)
    x = SparseBatch[Float](shape=[2, 2], fill=a, indices=[2], values=[b])
    _check(math.acosh(x), float.acosh(a), float.acosh(b))


def _pair(
    outputs: Tuple[SparseBatch[Float], SparseBatch[Float]],
    fill: Tuple[Float, Float], entry: Tuple[Float, Float],
) raises:
    _check(outputs[0], fill[0], entry[0])
    _check(outputs[1], fill[1], entry[1])


def test_tuple_catalog() raises:
    var c = ArithmeticContext(format=FloatFormat.binary64())
    var a = Float("0.25", context=c)
    var b = Float("0.5", context=c)
    var x = SparseBatch[Float](shape=[2, 2], fill=a, indices=[2], values=[b])
    _pair(math.sin_cos(x), float.sin_cos(a), float.sin_cos(b))
    _pair(math.sici(x), float.sici(a), float.sici(b))
    _pair(math.shichi(x), float.shichi(a), float.shichi(b))
    _pair(math.fresnel(x), float.fresnel(a), float.fresnel(b))


def test_independent_fills_and_signed_zero() raises:
    var zero = Float.zero()
    var neg = Float.zero(negative=True)
    var x = SparseBatch[Float](
        shape=[1_000_000, 1_000_000], fill=zero, indices=[0, 999_999_999_999],
        values=[neg, Float(1)],
    )
    var s, k = math.sin_cos(x)
    assert_equal(s.shape(), x.shape())
    assert_equal(k.shape(), x.shape())
    assert_equal(s.indices(), [0, 999_999_999_999])
    assert_equal(k.indices(), [999_999_999_999])
    assert_true(s[0].signbit())
    assert_true(s.fill_value().value().same_representation(zero))
    assert_true(k.fill_value().value().same_representation(cos(zero)))
    var se, ke = sparse_map[float.sin_cos](x)
    assert_equal(se.indices(), s.indices())
    assert_equal(ke.indices(), k.indices())
    assert_true(ke[-1].same_representation(k[-1]))
    assert_true(sin(k)[57].same_representation(sin(cos(zero))))


def test_pair_context_and_promotion() raises:
    var c = ArithmeticContext(format=FloatFormat(87))
    var q = Rational(1, 7)
    var x = SparseBatch[Rational](shape=[], fill=q)
    with assert_raises(contains="mapped index 0"):
        _ = math.sin_cos(x)
    var s, k = batch.sin_cos(x, context=c)
    var u, v = math.sin_cos(q, context=c)
    comptime assert type_of(s) == SparseBatch[Float]
    comptime assert type_of(k) == SparseBatch[Float]
    assert_equal(s.shape(), [])
    assert_equal(k[()].precision(), 87)
    assert_true(s[()].same_representation(u))
    assert_true(k[()].same_representation(v))
    var a = Ball(q)
    var b = Ball(1, q)
    var balls = SparseBatch[Ball](shape=[3], fill=a, indices=[0], values=[b])
    var bc = BallContext(80)
    var bs, bk = math.sin_cos(balls, context=bc)
    comptime assert type_of(bs) == SparseBatch[Ball]
    comptime assert type_of(bk) == SparseBatch[Ball]
    for i in range(3):
        var rs, rk = math.sin_cos(balls[i], context=bc)
        assert_true(bs[i].same_representation(rs))
        assert_true(bk[i].same_representation(rk))


def test_pair_unused_fills_and_logical_errors() raises:
    var trap = ArithmeticContext(trap_invalid=True)
    var inf = Float.infinity()
    var a = SparseBatch[Float](shape=[2, 3], fill=inf, indices=[0, 1], values=[Float(1), Float(0)])
    comptime first_gap = "mapped index 0: vmap failed at mapped index 2"
    with assert_raises(contains=first_gap):
        _ = math.sin_cos(a, context=trap)
    with assert_raises(contains=first_gap):
        _ = math.sin_cos(a.to_dense(), context=trap)
    var full = SparseBatch[Float](shape=[2], fill=inf, indices=[0, 1], values=[Float(1), Float(0)])
    var s, k = math.sin_cos(full, context=trap)
    assert_true(not s.fill_value() and not k.fill_value())
    assert_equal(s.stored_count(), 2)
    assert_equal(k.stored_count(), 2)
    var u, v = math.sin_cos(SparseBatch[Float](shape=[3, 0, 4], fill=inf), context=trap)
    assert_true(not u.fill_value() and not v.fill_value())
    assert_equal(u.shape(), [3, 0, 4])
    assert_equal(v.shape(), u.shape())


def test_lifted_sin_cos_matches_individual_scalars() raises:
    var ctx = ArithmeticContext(format=FloatFormat(81))
    var positions = List[Int]()
    var values = List[Float]()
    var fill = Float("0.3125")
    for i in range(4096):
        positions.append(i * 2)
        values.append(-fill if i % 2 == 0 else Float(1))
    var xs = SparseBatch[Float](shape=[128, 64], fill=fill, indices=positions, values=values)
    var dense = xs.to_dense()
    var old = get_num_threads()
    try:
        for workers in [1, 4]:
            set_num_threads(workers)
            var s, c = math.sin_cos(xs, context=ctx)
            var ds, dc = math.sin_cos(dense, context=ctx)
            assert_equal(s.stored_count(), 4096)
            assert_equal(c.stored_count(), 2048)
            assert_true(s.fill_value().value().same_representation(float.sin(fill, context=ctx)))
            assert_true(c.fill_value().value().same_representation(float.cos(fill, context=ctx)))
            for i in range(len(dense)):
                var expected_s = float.sin(dense[i], context=ctx)
                var expected_c = float.cos(dense[i], context=ctx)
                assert_true(s[i].same_representation(expected_s) and ds[i].same_representation(expected_s))
                assert_true(c[i].same_representation(expected_c) and dc[i].same_representation(expected_c))
    finally:
        set_num_threads(old)


def _split(x: Integer) raises -> Tuple[Integer, Integer]:
    if x < 0:
        raise Error(String("negative ", x))
    return (x, Integer(1))


def test_parallel_pair_order_and_cleanup() raises:
    var positions = List[Int]()
    var values = List[Integer]()
    for i in range(12000):
        positions.append(i * 3)
        values.append(Integer(i + 1))
    var good = SparseBatch[Integer](shape=[120, 300], fill=0, indices=positions, values=values)
    values[7890] = -1
    values[9000] = -2
    var bad = SparseBatch[Integer](shape=[120, 300], fill=0, indices=positions, values=values)
    var old = get_num_threads()
    try:
        for workers in [1, 4]:
            set_num_threads(workers)
            var numbers, ones = sparse_map[_split](good)
            assert_equal(numbers.indices(), positions)
            assert_equal(ones.stored_count(), 0)
            assert_equal(ones.fill_value().value(), 1)
            assert_equal(numbers[78, 270], 7891)
            with assert_raises(contains="mapped index 78: vmap failed at mapped index 270: negative -1"):
                _ = sparse_map[_split](bad)
    finally:
        set_num_threads(old)


def test_long_prefix_fill_pruning_and_first_error() raises:
    # The fill lies beyond the first block. One exception follows it.
    var gap = 70_000
    var indices = List[Int](capacity=gap + 1)
    for i in range(gap):
        indices.append(i)
    indices.append(gap + 2)
    var values = List[Integer](length=gap + 1, fill=2)
    var good = SparseBatch[Integer](shape=[gap + 3], fill=3, indices=indices, values=values)
    values[gap] = -3
    var suffix = SparseBatch[Integer](shape=[gap + 3], fill=3, indices=indices, values=values)
    var missing = SparseBatch[Integer](shape=[gap + 3], fill=-2, indices=indices, values=values)
    values[gap - 1] = -1
    var prefix = SparseBatch[Integer](shape=[gap + 3], fill=-2, indices=indices, values=values)
    var old = get_num_threads()
    try:
        for workers in [1, 4]:
            set_num_threads(workers)
            with assert_raises(contains="mapped index 69999: negative -1"):
                _ = sparse_map[_split](prefix)
            with assert_raises(contains="mapped index 70000: negative -2"):
                _ = sparse_map[_split](missing)
            with assert_raises(contains="mapped index 70002: negative -3"):
                _ = sparse_map[_split](suffix)
            var left, right = sparse_map[_split](good)
            assert_equal(left.indices(), indices)
            assert_equal(left[gap], 3)
            assert_equal(left[gap + 2], 2)
            assert_equal(right.stored_count(), 0)
            assert_equal(right.fill_value().value(), 1)
    finally:
        set_num_threads(old)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
