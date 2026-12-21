"""Profile sparse lane setup separately from reductions. See README.md."""

from std.sys import size_of
from std.testing import assert_equal
from std.time import perf_counter_ns
from apn_mojo import Float, Integer, SparseBatch, set_num_threads, sum, sum_sequential, sum_tree
from apn_mojo.batch._lanes import _LanePlan
from apn_mojo.batch._layout import _FlatLayout
from apn_mojo.batch._sparse_lanes import _SparseRuns


def profile_lane(n: Int, count: Int, clustered: Bool) raises:
    var indices = List[Int](capacity=count)
    var values = List[Float](capacity=count)
    for i in range(count):
        indices.append(i if clustered else i * (n // count))
        values.append(Float(2))
    var x = SparseBatch[Float](shape=[n], fill=Float(1), indices=indices, values=values)
    var plan = _LanePlan.over(_FlatLayout(x.shape()), List[Int](), True)
    var expected = Float(n + count)
    for sample in range(8):
        var start = perf_counter_ns()
        var runs = _SparseRuns[Float](x, plan)
        var setup = perf_counter_ns() - start
        var scratch = runs.keys.capacity() * size_of[Tuple[Int, Int]]()
        var metadata = (runs.offsets.capacity() + runs.indices.capacity()) * size_of[Int]()
        start = perf_counter_ns()
        var tree = sum_tree(x)
        var tree_time = perf_counter_ns() - start
        start = perf_counter_ns()
        var seq = sum_sequential(x)
        var seq_time = perf_counter_ns() - start
        start = perf_counter_ns()
        var once = sum(x)
        var sum_time = perf_counter_ns() - start
        assert_equal(tree, expected)
        assert_equal(seq, expected)
        assert_equal(once, expected)
        print("lane", n, count, Int(clustered), sample, scratch + metadata, setup, tree_time, seq_time, sum_time)


def profile_matrix(count: Int) raises:
    var n = 256 * 256
    var indices = List[Int](capacity=count)
    var values = List[Integer](capacity=count)
    for i in range(count):
        indices.append(i * (n // count))
        values.append(Integer(9))
    var x = SparseBatch[Integer](shape=[256, 256], fill=2, indices=indices, values=values)
    var dense = x.to_dense()
    var expected = Integer(2 * n + 7 * count)
    var rows = sum(dense, axis=1)
    var cols = sum(dense, axis=0)
    for sample in range(8):
        var start = perf_counter_ns()
        var total = sum(x)
        var flat = perf_counter_ns() - start
        start = perf_counter_ns()
        var a = sum(x, axis=1)
        var row_time = perf_counter_ns() - start
        start = perf_counter_ns()
        var b = sum(x, axis=0)
        var col_time = perf_counter_ns() - start
        assert_equal(total, expected)
        assert_equal(a.to_dense().to_list(), rows.to_list())
        assert_equal(b.to_dense().to_list(), cols.to_list())
        print("matrix", count, sample, flat, row_time, col_time)


def main() raises:
    set_num_threads(1)
    for n in [256, 65536]:
        for count in [0, 1, n // 16, n // 2, n]:
            profile_lane(n, count, False)
        profile_lane(n, n // 2, True)
    profile_lane(1_000_000_000_000, 16, False)
    for count in [4096, 32768, 65536]:
        profile_matrix(count)
