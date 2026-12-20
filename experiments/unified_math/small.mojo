"""One fixed loop per operation. Only the call spelling changes between builds."""

from std.time import perf_counter_ns
from apn_mojo import (
    ArithmeticContext, Batch, Float, FloatFormat, SparseBatch, batch, exp,
    float, set_num_threads, sin, sin_cos, sparse_map,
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


@no_inline
def time_dense_pair(x: Batch[Float], n: Int) raises -> Int:
    var valid = 0
    var start = perf_counter_ns()
    for _ in range(n):
        var first, second = batch.sin_cos(x)
        valid += Int(first[0].is_finite()) + Int(second[0].is_finite())
    var elapsed = perf_counter_ns() - start
    if valid != 2 * n:
        raise Error("Unexpected dense pair.")
    return Int(elapsed) // n


@no_inline
def time_sparse_pair(x: SparseBatch[Float], n: Int) raises -> Int:
    var count = 0
    var start = perf_counter_ns()
    for _ in range(n):
        var first, second = sparse_map[float.sin_cos](x)
        count += first.stored_count() + second.stored_count()
    var elapsed = perf_counter_ns() - start
    if count != 2 * n * x.stored_count():
        raise Error("Unexpected sparse pair storage.")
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
    var indices = List[Int]()
    var values = List[Float]()
    for i in range(64):
        indices.append(i * 17)
        values.append(x)
    var many = SparseBatch[Float](shape=sparse.shape(), fill=zero, indices=indices, values=values)
    print(time_dense_pair(vector, 2500))
    print(time_dense_pair(Batch[Float](values), 50))
    print(time_sparse_pair(SparseBatch[Float](shape=sparse.shape(), fill=zero), 5000))
    print(time_sparse_pair(sparse, 1300))
    print(time_sparse_pair(many, 45))
