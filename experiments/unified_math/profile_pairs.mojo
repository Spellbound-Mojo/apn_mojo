"""Attribute sparse sin_cos costs inside the staged package, with one APN worker."""

from std.sys import argv, size_of
from std.testing import assert_equal, assert_true
from std.time import perf_counter_ns
from apn_mojo import ArithmeticContext, Float, FloatFormat, SparseBatch, cos, float, set_num_threads, sin, sin_cos
# The profiler needs the exact boundaries on either side of the existing executor.
from apn_mojo.batch._values import _Values
from apn_mojo.batch.sparse import _Entries, _collect, _collect_pair, _map
from apn_mojo.float._arithmetic import _FloatArgument

comptime Sparse = SparseBatch[Float]
comptime Pair = Tuple[Float, Float]
comptime Outputs = Tuple[Sparse, Sparse]
comptime Context = Optional[ArithmeticContext]


def _pairs(x: Sparse) raises -> _Values[Pair]:
    return _map[Float, _FloatArgument, Context, Pair, float.sin_cos](x, Context())


def _singles(x: Sparse) raises -> Tuple[_Values[Float], _Values[Float]]:
    return (
        _map[Float, _FloatArgument, Context, Float, float.sin](x, Context()),
        _map[Float, _FloatArgument, Context, Float, float.cos](x, Context()),
    )


def _together[reserve: Bool](x: Sparse, pairs: _Values[Pair]) raises -> Outputs:
    """Benchmark-only control. Keep the same checked append and independent fills."""
    ref data = x._data[]
    var s = Optional[Float]()
    var c = Optional[Float]()
    if data.gap < data.size:
        s = pairs[data.gap][0]
        c = pairs[data.gap][1]
    var left = _Entries[Float](x.shape(), s)
    var right = _Entries[Float](x.shape(), c)
    var count = len(data.indices)
    comptime if reserve:
        # This upper bound fits both outputs because the input is already Float.
        left.indices.reserve(count)
        left.values.reserve(count)
        right.indices.reserve(count)
        right.values.reserve(count)
    for i in range(count):
        ref pair = pairs[i if i < data.gap else i + 1]
        left.append(data.indices[i], pair[0])
        right.append(data.indices[i], pair[1])
    return (Sparse(_entries=left^), Sparse(_entries=right^))


def _check(actual: Sparse, expected: Sparse) raises:
    ref a = actual._data[]
    ref b = expected._data[]
    assert_equal(a.shape, b.shape)
    assert_equal(a.indices, b.indices)
    assert_equal(a.gap, b.gap)
    assert_equal(Bool(a.fill), Bool(b.fill))
    if a.fill:
        assert_true(a.fill.value().same_representation(b.fill.value()))
    assert_equal(len(a.values), len(b.values))
    for i in range(len(a.values)):
        assert_true(a.values[i].same_representation(b.values[i]))


def _capacity(x: Sparse) -> Int:
    ref data = x._data[]
    return data.indices.capacity() * size_of[Int]() + data.values.capacity() * size_of[Float]()


def _verify(x: Sparse, pairs: _Values[Pair]) raises -> Int:
    var s = sin(x)
    var c = cos(x)
    var first, second = sin_cos(x)
    _check(first, s)
    _check(second, c)
    comptime for i in range(2):
        var a, b = _together[Bool(i)](x, pairs)
        _check(a, s)
        _check(b, c)
        comptime if i == 1:
            print("capacity", x.stored_count(), s.stored_count(), c.stored_count(),
                  _capacity(first) + _capacity(second), _capacity(a) + _capacity(b))
    return s.stored_count() + c.stored_count()


@no_inline
def _observe(pairs: _Values[Pair]) -> Int:
    return Int(pairs[0][0].is_finite()) + Int(pairs[len(pairs) - 1][1].is_finite())


@no_inline
def _observe(s: _Values[Float], c: _Values[Float]) -> Int:
    return Int(s[0].is_finite()) + Int(c[len(c) - 1].is_finite())


def _pack[paired: Bool](s: _Values[Float], c: _Values[Float]) -> Int:
    """Same two input streams, exact capacity and owner destruction in both cases."""
    comptime if paired:
        var pairs = _Values[Pair](List[Pair](capacity=len(s)))
        for i in range(len(s)):
            pairs.append((s[i], c[i]))
        return _observe(pairs)
    else:
        var left = _Values[Float](List[Float](capacity=len(s)))
        var right = _Values[Float](List[Float](capacity=len(s)))
        for i in range(len(s)):
            left.append(s[i])
            right.append(c[i])
        return _observe(left, right)


@no_inline
def _time[mode: StaticString](
    x: Sparse, slots: List[Float], pairs: _Values[Pair], s: _Values[Float], c: _Values[Float],
    stored: Int, repetitions: Int,
) raises:
    var n = repetitions
    var expected = stored
    comptime if mode == "pack" or mode == "pack_pair" or mode == "map" or mode == "map_pair":
        expected = 2
    comptime if mode == "scalar" or mode == "scalar_pair":
        expected = 2 * len(slots)
    comptime if mode == "pack" or mode == "pack_pair":
        n *= 20
    comptime if mode == "collect" or mode == "collect_pair" or mode == "together" or mode == "reserve":
        n *= 8
    var checksum = 0
    var start = perf_counter_ns()
    for _ in range(n):
        comptime if mode == "scalar":
            for v in slots:
                checksum += Int(float.sin(v).is_finite())
            for v in slots:
                checksum += Int(float.cos(v).is_finite())
        elif mode == "scalar_pair":
            for v in slots:
                var a, b = float.sin_cos(v)
                checksum += Int(a.is_finite()) + Int(b.is_finite())
        elif mode == "pack" or mode == "pack_pair":
            checksum += _pack[mode == "pack_pair"](s, c)
        elif mode == "map":
            var a, b = _singles(x)
            checksum += _observe(a, b)
        elif mode == "map_pair":
            checksum += _observe(_pairs(x))
        else:
            var result: Outputs
            comptime if mode == "collect":
                result = (_collect[Float, 0](x, s), _collect[Float, 0](x, c))
            elif mode == "collect_pair":
                result = _collect_pair(x, pairs)
            elif mode == "together" or mode == "reserve":
                result = _together[mode == "reserve"](x, pairs)
            elif mode == "full":
                result = (sin(x), cos(x))
            elif mode == "full_pair":
                result = sin_cos(x)
            else:
                comptime assert mode == "full_together" or mode == "full_reserve"
                result = _together[mode == "full_reserve"](x, _pairs(x))
            checksum += result[0].stored_count() + result[1].stored_count()
    var elapsed = perf_counter_ns() - start
    assert_equal(checksum, n * expected)
    print(mode, n, elapsed)


comptime MODES = (
    "scalar", "scalar_pair", "pack", "pack_pair", "map", "map_pair", "collect",
    "collect_pair", "together", "reserve", "full", "full_pair", "full_together", "full_reserve",
)


def _sample(x: Sparse, reps: Int, reverse: Bool) raises:
    var pairs = _pairs(x)
    var s, c = _singles(x)
    var stored = _verify(x, pairs)
    ref data = x._data[]
    var slots = data.values.copy()
    if data.fill:
        slots.insert(data.gap, data.fill.value())
    assert_equal(len(pairs), len(slots))
    assert_equal(len(s), len(slots))
    assert_equal(len(c), len(slots))
    for i in range(len(slots)):
        assert_true(pairs[i][0].same_representation(s[i]))
        assert_true(pairs[i][1].same_representation(c[i]))
    if reps == 0:
        return
    print("case", x.stored_count(), stored, len(slots))
    comptime for i in range(len(MODES)):
        if reverse:
            _time[MODES[len(MODES) - i - 1]](x, slots, pairs, s, c, stored, reps)
        else:
            _time[MODES[i]](x, slots, pairs, s, c, stored, reps)


def main() raises:
    set_num_threads(1)
    var mode = String(argv()[1]) if len(argv()) > 1 else String("check")
    var reverse = mode == "reverse"
    var check = mode == "check"
    var ctx = ArithmeticContext(format=FloatFormat.binary64())
    var zero = Float(0, context=ctx)
    var negative = Float.zero(negative=True, context=ctx)
    var v = Float("0.3125", context=ctx)
    print("bytes", size_of[Float](), size_of[Pair](), size_of[Int]())
    _sample(Sparse(shape=[0], fill=zero), 0, False)
    _sample(Sparse(shape=[], fill=v), 0, False)
    _sample(Sparse(shape=[2], fill=zero, indices=[0, 1], values=[v, negative]), 0, False)
    _sample(Sparse(shape=[5], fill=v, indices=[1, 3], values=[zero, negative]), 0, False)
    for case_id in [0, 2, 64, 1024, 4096, -64, -4096]:
        var count = abs(case_id)
        var indices = List[Int]()
        var values = List[Float]()
        for i in range(count):
            indices.append(i * 17)
            var prune = case_id == -4096 or (case_id == -64 and i % 2 == 0)
            values.append(negative if prune else v)
        if count == 2:
            values[1] = Float(1, context=ctx)
        var x = Sparse(shape=[1_000_000, 1_000_000], fill=zero, indices=indices, values=values)
        var reps = 1 if check else max(1, 1700 // (count + 1))
        _sample(x, reps, reverse)
