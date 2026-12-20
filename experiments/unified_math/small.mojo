"""One fixed loop per operation. Only the call spelling changes between builds."""

from std.time import perf_counter_ns
from apn_mojo import (
    ArithmeticContext, Batch, Float, FloatFormat, SparseBatch, batch, exp,
    float, set_num_threads, sin, sparse_map,
)


@no_inline
def time_scalar(x: Float, n: Int) raises -> Int:
    var valid = 0
    var start = perf_counter_ns()
    for _ in range(n):
        valid += Int(sin(x).is_finite())
    var elapsed = perf_counter_ns() - start
    if valid != n:
        raise Error("Unexpected scalar result.")
    return Int(elapsed) // n


@no_inline
def time_dense(x: Batch[Float], n: Int) raises -> Int:
    var valid = 0
    var start = perf_counter_ns()
    for _ in range(n):
        valid += Int(batch.sin(x)[0].is_finite())
    var elapsed = perf_counter_ns() - start
    if valid != n:
        raise Error("Unexpected dense result.")
    return Int(elapsed) // n


@no_inline
def time_sparse[chain: Bool](x: SparseBatch[Float], n: Int) raises -> Int:
    var count = 0
    var start = perf_counter_ns()
    for _ in range(n):
        comptime if chain:
            count += sparse_map[float.sin](sparse_map[float.exp](x)).stored_count()
        else:
            count += sparse_map[float.sin](x).stored_count()
    var elapsed = perf_counter_ns() - start
    if count != 2 * n:
        raise Error("Unexpected sparse storage.")
    return Int(elapsed) // n


def main() raises:
    set_num_threads(1)
    var c = ArithmeticContext(format=FloatFormat.binary64())
    var zero = Float(0, context=c)
    var x = Float("0.3125", context=c)
    var vector = Batch[Float]([zero])
    var rank_zero = Batch[Float](x)
    var nonzero = Batch[Float]([x])
    var sparse = SparseBatch[Float](
        shape=[1_000_000, 1_000_000], fill=zero,
        indices=[0, 17], values=[x, Float(1, context=c)],
    )
    print(time_scalar(x, 6000))
    print(time_dense(vector, 5000))
    print(time_dense(rank_zero, 2500))
    print(time_dense(nonzero, 2500))
    print(time_sparse[False](sparse, 2000))
    print(time_sparse[True](sparse, 800))
