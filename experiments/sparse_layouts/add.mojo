"""Time sparse Integer addition with shared, equal, nearly equal and disjoint positions."""

from std.sys import argv
from std.testing import assert_equal
from std.time import perf_counter_ns
from apn_mojo import Integer, SparseBatch, add, set_num_threads


def _time(
    name: StaticString, left: SparseBatch[Integer], right: SparseBatch[Integer],
    expected: Int, first: Int, penultimate: Int, samples: Int,
) raises:
    for i in range(samples):
        var start = perf_counter_ns()
        var result = add(left, right)
        var elapsed = perf_counter_ns() - start
        assert_equal(result.stored_count(), expected)
        assert_equal(result[0], Integer(first))
        assert_equal(result[-2], Integer(penultimate))
        print(name, i, elapsed)


def main() raises:
    set_num_threads(Int(argv()[1]))
    var samples = Int(argv()[2])
    var n = Int(argv()[3]) if len(argv()) > 3 else 65536
    if n < 2 or n > Int.max // 3:
        raise Error("The stored count must be between 2 and Int.max // 3.")
    var left = List[Int](capacity=n)
    var right = List[Int](capacity=n)
    for i in range(n):
        left.append(i * 3)
        right.append(i * 3 + 1)
    var values = List[Integer](length=n, fill=2)
    var x = SparseBatch[Integer](shape=[3 * n], fill=0, indices=left, values=values)
    var independent = SparseBatch[Integer](shape=x.shape(), fill=0, indices=left, values=values)
    var y = SparseBatch[Integer](shape=x.shape(), fill=1, indices=right, values=values)
    left[n - 1] += 1
    var z = SparseBatch[Integer](shape=x.shape(), fill=1, indices=left, values=values)
    _time("equal", x, x, n, 4, 0, samples)
    _time("independent", x, independent, n, 4, 0, samples)
    _time("near", x, z, n + 1, 4, 2, samples)
    _time("disjoint", x, y, 2 * n, 3, 2, samples)
