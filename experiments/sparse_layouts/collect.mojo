"""Peak requested bytes and elapsed time for sparse lifting. See collect.sh."""

from std.ffi import external_call
from std.sys import argv
from std.testing import assert_equal
from std.time import perf_counter_ns
from apn_mojo import Float, Integer, SparseBatch, add, clip, float, hyp2f1, multiply, set_num_threads, sparse_map
from apn_mojo.batch.functions import _align


def _identity(value: Float) raises -> Float:
    return value


def _pair(value: Float) raises -> Tuple[Float, Float]:
    return (value, float.abs(value))


def _fold(value: Float) raises -> Tuple[Float, Float]:
    var folded = float.abs(value)
    return (folded, folded)


def _start() -> Int:
    external_call["profile_begin", NoneType]()
    return Int(perf_counter_ns())


def _stop(start: Int, name: StaticString, n: Int, sample: Int):
    var elapsed = Int(perf_counter_ns()) - start
    var retained = external_call["profile_end", Int]()
    var peak = external_call["profile_peak", Int]()
    print(name, n, sample, peak, retained, elapsed)


def _unary(n: Int, layout: StaticString, samples: Int) raises:
    var indices = List[Int](capacity=n)
    var values = List[Float](capacity=n)
    for i in range(n):
        indices.append(i if layout != "early" else 2 * i)
        values.append(Float(-1))
    var size = 2 * n if layout == "early" else n + Int(layout == "late")
    var x = SparseBatch[Float](shape=[size], fill=Float(1), indices=indices, values=values)
    for i in range(samples):
        var t = _start()
        var folded = sparse_map[_fold](x)
        _stop(t, layout, n, i)
        var stored = n if layout == "full" else 0
        assert_equal(folded[0].stored_count(), stored)
        assert_equal(folded[1].stored_count(), stored)
        assert_equal(folded[1][size - 1], Float(1))
        if layout != "early":
            continue
        t = _start()
        var pair = sparse_map[_pair](x)
        _stop(t, "split", n, i)
        assert_equal(pair[0].stored_count(), n)
        assert_equal(pair[1].stored_count(), 0)
        assert_equal(pair[0][size - 2], Float(-1))
        t = _start()
        var same = sparse_map[_identity](x)
        _stop(t, "keep", n, i)
        assert_equal(same.stored_count(), n)
        assert_equal(same[size - 2], Float(-1))
        t = _start()
        var pruned = sparse_map[float.abs](x)
        _stop(t, "prune", n, i)
        assert_equal(pruned.stored_count(), 0)
        assert_equal(pruned[0], Float(1))
    assert_equal(x.stored_count(), n)


def _mostly_pruned(n: Int, samples: Int, *, prefix: Int = -1) raises:
    var indices = List[Int](capacity=n)
    var values = List[Float](capacity=n)
    for i in range(n):
        indices.append(2 * i + 1)
        var keep = i < prefix if prefix >= 0 else i % 64 == 0
        values.append(Float(-2 if keep else -1))
    var x = SparseBatch[Float](shape=[2 * n], fill=Float(1), indices=indices, values=values)
    for i in range(samples):
        var t = _start()
        var folded = sparse_map[float.abs](x)
        if prefix >= 0:
            _stop(t, "prefix", prefix, i)
            assert_equal(folded.stored_count(), prefix)
            if prefix:
                assert_equal(folded[2 * prefix - 1], Float(2))
            if prefix < n:
                assert_equal(folded[2 * prefix + 1], Float(1))
        else:
            _stop(t, "one-in-64", n, i)
            assert_equal(folded.stored_count(), n // 64)
            assert_equal(folded[2 * (n - 64) + 1], Float(2))
            assert_equal(folded[2 * n - 1], Float(1))
    assert_equal(x.stored_count(), n)


def _broadcast(rows: Int, width: Int, samples: Int) raises:
    var columns = List[Int]()
    for i in range(width // 2):
        columns.append(2 * i)
    var x = SparseBatch[Integer](
        shape=[1, width], fill=1, indices=columns, values=List[Integer](length=len(columns), fill=2),
    )
    var y = SparseBatch[Integer](shape=[rows, 1], fill=0)
    var n = rows * len(columns)
    for i in range(samples):
        var t = _start()
        var alignment = _align((x, y))
        _stop(t, "alignment", n, i)
        assert_equal(len(alignment.slots), n)
        assert_equal(alignment.gap, 1)
        assert_equal(alignment.slots[n - 1].columns[0], width // 2 - 1)
        t = _start()
        var a = multiply(x, y)
        _stop(t, "broadcast-prune", n, i)
        assert_equal(a.stored_count(), 0)
        assert_equal(a[2 * n - 2], Integer(0))
        t = _start()
        var b = add(x, y)
        _stop(t, "broadcast-keep", n, i)
        assert_equal(b.stored_count(), n)
        assert_equal(b[2 * n - 2], Integer(2))
    assert_equal(x.stored_count(), len(columns))
    assert_equal(y.stored_count(), 0)


def _nested_broadcast(samples: Int) raises:
    var entries = List[Int]()
    var values = List[Integer]()
    for i in range(512):
        entries.append(i * 2)
        values.append(Integer(i + 1))
    var x = SparseBatch[Integer](shape=[1, 32, 1, 32], fill=0, indices=entries, values=values)
    var y = SparseBatch[Integer](shape=[16, 1, 16, 1], fill=0)
    var target: List[Int] = [16, 32, 16, 32]
    var n = 16 * 16 * 512
    for i in range(samples):
        var t = _start()
        var plan = _align((x, y))
        _stop(t, "nested-alignment", n, i)
        assert_equal(len(plan.slots), n)
        assert_equal(plan.gap, 1)
        assert_equal(plan.slots[n - 1].columns[0], 511)
        t = _start()
        var expanded = x.broadcast_to(target, max_stored=n)
        _stop(t, "nested-explicit", n, i)
        assert_equal(expanded.stored_count(), n)
        assert_equal(expanded[15, 31, 15, 30], Integer(512))
        assert_equal(expanded[7, 9, 2, 6], Integer(148))
    assert_equal(x.stored_count(), 512)


def _arities(n: Int, samples: Int, *, plans: Bool = True) raises:
    # The operands share positions to isolate the cost of the slot rows.
    var indices = List[Int](capacity=n)
    for i in range(n):
        indices.append(2 * i)
    var x = SparseBatch[Integer](
        shape=[2 * n], fill=-1, indices=indices, values=List[Integer](length=n, fill=2),
    )
    var lower = SparseBatch[Integer](
        shape=[2 * n], fill=0, indices=indices, values=List[Integer](length=n, fill=1),
    )
    var upper = SparseBatch[Integer](
        shape=[2 * n], fill=4, indices=indices, values=List[Integer](length=n, fill=3),
    )
    var zero = Integer(0)
    for i in range(samples):
        if plans:
            var start = _start()
            var triple = _align((x, lower, upper))
            _stop(start, "ternary-alignment", n, i)
            assert_equal(triple.gap, 1)
            start = _start()
            var mixed = _align((x, zero, upper))
            _stop(start, "mixed-ternary-alignment", n, i)
            assert_equal(mixed.gap, 1)
            start = _start()
            var four = _align((x, lower, upper, x))
            _stop(start, "quaternary-alignment", n, i)
            assert_equal(four.gap, 1)
            start = _start()
            var two = _align((zero, x, zero, upper))
            _stop(start, "mixed-quaternary-alignment", n, i)
            assert_equal(two.gap, 1)
        var t = _start()
        var clipped = clip(x, lower, upper)
        _stop(t, "clip", n, i)
        assert_equal(clipped.stored_count(), n)
        assert_equal(clipped[2 * n - 2], Integer(2))
        assert_equal(clipped[2 * n - 1], zero)
        t = _start()
        var bound = clip(x, zero, upper)
        _stop(t, "mixed-clip", n, i)
        assert_equal(bound.stored_count(), n)
        assert_equal(bound[2 * n - 2], Integer(2))
        assert_equal(bound[2 * n - 1], zero)


def _four_inputs(samples: Int) raises:
    # F(-1, 2; 4; 1/2) = 3/4. The common fill has argument zero.
    var n = 1024
    var indices = List[Int](capacity=n)
    for i in range(n):
        indices.append(2 * i)
    var a = SparseBatch[Float](
        shape=[2 * n], fill=Float(-2), indices=indices, values=List[Float](length=n, fill=Float(-1)),
    )
    var b = SparseBatch[Float](
        shape=[2 * n], fill=Float(1), indices=indices, values=List[Float](length=n, fill=Float(2)),
    )
    var c = SparseBatch[Float](
        shape=[2 * n], fill=Float(3), indices=indices, values=List[Float](length=n, fill=Float(4)),
    )
    var x = SparseBatch[Float](
        shape=[2 * n], fill=Float(0), indices=indices, values=List[Float](length=n, fill=Float("0.5")),
    )
    for i in range(samples):
        var t = _start()
        var result = hyp2f1(a, b, c, x)
        _stop(t, "hyp2f1", n, i)
        assert_equal(result.stored_count(), n)
        assert_equal(result[2 * n - 2], Float("0.75"))
        assert_equal(result[2 * n - 1], Float(1))


def main() raises:
    set_num_threads(Int(argv()[1]))
    var samples = Int(argv()[2])
    if len(argv()) == 5 and argv()[3] == "clip":
        _arities(Int(argv()[4]), samples, plans=False)
        return
    if len(argv()) == 4 and argv()[3] == "prefix":
        for keep in [0, 1, 14561, 14562, 14563, 29124, 29125, 32768, 65536, 72814, 100000, 131072]:
            _mostly_pruned(131072, samples, prefix=keep)
        return
    for n in [64, 4096, 131072]:
        _unary(n, "early", samples)
        _unary(n, "late", samples)
        _unary(n, "full", samples)
    _mostly_pruned(131072, samples)
    _broadcast(256, 1024, samples)
    _nested_broadcast(samples)
    for n in [64, 131072]:
        _arities(n, samples)
    _four_inputs(samples)
