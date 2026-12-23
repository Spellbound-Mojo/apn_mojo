"""Log-weight reductions checked against independent bounds and scalar identities."""

from std.testing import TestSuite, assert_equal, assert_raises, assert_true
from apn_mojo import (
    ArithmeticContext, Batch, Float, FloatFormat, Integer, Rational, RoundingMode, SparseBatch,
    batch, get_num_threads, ldexp, log, logaddexp, logsumexp, set_num_threads,
)


def test_logsumexp_against_arb() raises:
    var text: String
    with open("tests/fixtures/logsumexp.txt", "r") as source:
        text = source.read()
    var rows = 0
    for line in text.splitlines():
        var fields = line.split(" ")
        var lo = Rational.parse(String(fields[0]))
        var hi = Rational.parse(String(fields[1]))
        var values = List[Rational]()
        for i in range(2, len(fields)):
            values.append(Rational.parse(String(fields[i])))
        var x = Batch[Rational](values^)
        for p in [2, 17, 53, 137]:
            for mode in [RoundingMode.nearest_even, RoundingMode.toward_zero, RoundingMode.toward_negative,
                         RoundingMode.toward_positive, RoundingMode.away_from_zero]:
                var c = ArithmeticContext(format=FloatFormat(p), rounding=mode)
                var expected = Float(lo, context=c)
                assert_true(expected.same_representation(Float(hi, context=c)), String("Arb bounds, row ", rows, " at ", c))
                var actual = logsumexp(x, context=c)
                assert_true(actual.same_representation(expected), String("row ", rows, " at ", c))
                assert_true(actual.same_representation(logsumexp(x[::-1], context=c)))
        rows += 1
    assert_equal(rows, 12)


def test_two_log_weights_and_formats() raises:
    var a = Batch[Float]([Float(0), Float(2), Float(-1), Float(-1000), Float(0), Float(999)])
    var b = Batch[Float]([Float(-1000), Float(-37), Float(-1), Float(-1001), Float(0), Float(1000)])
    for i in range(len(a)):
        var pair = Batch[Float]([a[i], b[i]])
        for mode in [RoundingMode.nearest_even, RoundingMode.toward_zero, RoundingMode.toward_negative,
                     RoundingMode.toward_positive, RoundingMode.away_from_zero]:
            var c = ArithmeticContext(format=FloatFormat(53), rounding=mode)
            assert_true(logsumexp(pair, context=c).same_representation(logaddexp(a[i], b[i], context=c)))
    var c = ArithmeticContext(format=FloatFormat(19))
    var other = ArithmeticContext(format=FloatFormat.binary64())
    var zeros = Batch[Float]([Float(0, context=c), Float(0)])
    assert_equal(logsumexp(zeros).precision(), 128)
    var mixed = Batch[Float]([Float(0, context=c), Float(0, context=other)])
    with assert_raises(contains="logsumexp element 1"):
        _ = logsumexp(mixed)
    assert_equal(logsumexp(mixed, context=c), log(Float(2), context=c))


def test_empty_lanes_and_special_values() raises:
    var inf = Float.infinity()
    var nan = Float.nan()
    var zero = Float.zero(negative=True)
    var trap = ArithmeticContext(trap_divide_by_zero=True, trap_invalid=True, trap_inexact=True)
    assert_equal(logsumexp(Batch[Float](), context=trap), -inf)
    assert_equal(logsumexp(Batch[Float]([-inf, -inf]), context=trap), -inf)
    assert_equal(logsumexp(Batch[Float]([-inf, inf]), context=trap), inf)
    assert_true(logsumexp(Batch[Float]([nan, inf]), context=trap).is_nan())
    assert_true(logsumexp(Batch[Float]([-inf, zero, -inf]), context=trap).same_representation(zero))
    var empty = SparseBatch[Float](shape=[2, 0, 3], fill=nan)
    var reduced = logsumexp(empty, axis=1, keepdims=True)
    assert_equal(reduced.shape(), [2, 1, 3])
    assert_equal(reduced.indices(), List[Int]())
    assert_equal(reduced[2], -inf)
    assert_equal(logsumexp(empty, axis=[2, 0]).size(), 0)
    var x = SparseBatch[Float](shape=[3], fill=nan, indices=[0, 1, 2], values=[-inf, Float(3), -inf])
    assert_equal(logsumexp(x, context=trap), Float(3))


def test_exact_inputs_axes_and_budget() raises:
    var a = Batch[Integer]([0, 1, 2, 3, 4, 5], shape=[2, 3])
    with assert_raises(contains="ArithmeticContext"):
        _ = logsumexp(a)
    var b = Batch[Rational]([Rational(1, 3)])
    with assert_raises(contains="ArithmeticContext"):
        _ = logsumexp(b, axis=0)
    var c = ArithmeticContext(format=FloatFormat(71))
    var rows = batch.logsumexp(a.transpose(), axis=-1, keepdims=True, context=c)
    comptime assert type_of(rows) == Batch[Float]
    assert_equal(rows.shape(), [3, 1])
    for i in range(3):
        assert_equal(rows[i], logaddexp(a[i], a[i + 3], context=c))
    assert_equal(logsumexp(a, axis=[-1, 0], context=c).item(), logsumexp(a, context=c))
    assert_equal(logsumexp(a, axis=[], context=c)[4], Float(4))
    with assert_raises(contains="twice"):
        _ = logsumexp(a, axis=[0, -2], context=c)
    with assert_raises():
        _ = logsumexp(a, axis=2, context=c)
    var budget = ArithmeticContext(format=FloatFormat(53), max_precision=53)
    assert_true(logsumexp(b, context=budget).same_representation(Float(Rational(1, 3), context=budget)))
    with assert_raises(contains="logsumexp"):
        _ = logsumexp(a, context=budget)
    with assert_raises():
        _ = logsumexp(a, context=ArithmeticContext(trap_inexact=True))


def test_sparse_fill_counts_and_views() raises:
    var n = 1_000_000_000_000
    var c = ArithmeticContext(format=FloatFormat(137))
    var zeros = SparseBatch[Integer](shape=[Int.max], fill=0)
    assert_equal(logsumexp(zeros, context=c), log(Integer(Int.max), context=c))
    # Individually negligible tails change the rounded answer together.
    var many = SparseBatch[Float](shape=[Int.max], fill=Float(-50), indices=[7], values=[Float(1)])
    assert_true(logsumexp(many, context=ArithmeticContext(format=FloatFormat(32))) > 1)
    var grid = SparseBatch[Float](shape=[n, 3], fill=Float(0), indices=[3, 4, 7], values=[
        Float(2), Float(-1), Float.infinity(negative=True),
    ])
    var z = logsumexp(grid, axis=1)
    comptime assert type_of(z) == SparseBatch[Float]
    assert_equal(z.indices(), [1, 2])
    assert_equal(z[0], log(Float(3)))
    assert_equal(z[1], logsumexp(Batch[Float]([Float(2), Float(-1), Float(0)])))
    assert_equal(z[2], log(Float(2)))
    var t = batch.logsumexp(grid.transpose(), axis=0)
    assert_equal(t.indices(), z.indices())
    assert_equal(t[1], z[1])
    var equal = SparseBatch[Rational](shape=[19], fill=Rational(2, 7),
        indices=[0, 4, 13, 16], values=[Rational(1), Rational(3), Rational(-3), Rational(3)])
    assert_true(logsumexp(equal, context=c).same_representation(logsumexp(equal.to_dense(), context=c)))


def test_extreme_gaps_and_rounding_boundaries() raises:
    var up = ArithmeticContext(format=FloatFormat(2), rounding=RoundingMode.toward_positive)
    var nearest = ArithmeticContext(format=FloatFormat(2))
    var remote = -ldexp(Float(1), 90)
    var a = Batch[Float]([Float(1), remote, remote])
    assert_equal(logsumexp(a, context=up), Float("1.5"))
    assert_equal(logsumexp(a, context=nearest), Float(1))
    # The correction moves an exact midpoint to the upper side.
    var mid = Batch[Float]([Float("1.25"), remote, remote])
    assert_equal(logsumexp(mid, context=nearest), Float("1.5"))
    var under = Batch[Float]([Float(0), remote, remote])
    assert_true(logsumexp(under).is_zero())
    assert_true(logsumexp(under, context=up) > 0)
    with assert_raises():
        _ = logsumexp(under, context=ArithmeticContext(trap_underflow=True))
    var huge = ldexp(Float(1), Int(1) << 40)
    var high = Batch[Float]([huge, huge, -huge])
    assert_equal(logsumexp(high), huge)
    assert_true(logsumexp(high, context=up) > huge)
    assert_equal(logsumexp(Batch[Float]([-huge, -huge, -huge])), -huge)
    var tight = ArithmeticContext(format=FloatFormat.binary64(), trap_overflow=True, trap_underflow=True)
    var shifted = Batch[Float]([Float(10000), Float(9999), remote])
    assert_equal(logsumexp(shifted, context=tight), logaddexp(Float(10000), Float(9999), context=tight))
    with assert_raises():
        _ = logsumexp(high, context=tight)
    # The two inputs agree in their first 64 significant bits. Only the
    # difference may be rounded when bounding the correction.
    var offset = Integer(1) << 200
    var wide = ArithmeticContext(format=FloatFormat(256), rounding=RoundingMode.toward_positive)
    var weights = Batch[Integer]([offset, offset - 10000, offset - 20000])
    var next_value = Rational(offset) + Rational(1, Int(1) << 55)
    assert_equal(logsumexp(weights, context=wide), Float(next_value, context=wide))
    assert_equal(logaddexp(offset, offset - 10000, context=wide), Float(next_value, context=wide))


def test_lane_scheduling() raises:
    var values = List[Float]()
    for k in range(2048):
        values.append(Float((k % 5) - 3))
    var grid = Batch[Float](values^, shape=[512, 4])
    var old = get_num_threads()
    try:
        set_num_threads(1)
        var reference = logsumexp(grid, axis=1)
        set_num_threads(4)
        var actual = logsumexp(grid, axis=1)
        for i in range(512):
            assert_true(actual[i].same_representation(reference[i]))
    finally:
        set_num_threads(old)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
