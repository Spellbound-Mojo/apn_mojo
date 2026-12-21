"""Time public operations separately from experimental coordinate indexes."""

from std.bit import pop_count
from std.sys import size_of
from std.testing import assert_equal
from std.time import perf_counter_ns
from apn_mojo.batch.value import _UnaryBatch
from apn_mojo import Batch, Integer, SparseBatch, set_num_threads, sum

comptime N = 65536
comptime QUERIES = 8192
comptime Dense = Batch[Integer]
comptime Sparse = SparseBatch[Integer]


def _permutation(i: Int) -> Int:
    # A bijection on 16 bits. A different permutation drives the queries.
    var x = (i * 40503 + 23) & 65535
    return ((x ^ (x >> 7)) * 2531) & 65535


struct _Directory(Movable):
    """Coordinate-only CSR, CSC or a bitmap with rank per 64-position block."""

    var offsets: List[Int]
    var keys: List[Int]
    var masks: List[UInt64]

    def __init__(out self, indices: List[Int], cols: Int, method: Int):
        self.keys = List[Int]()
        self.masks = List[UInt64]()
        if method == 0:
            self.offsets = List[Int]()
            return
        if method == 3:
            self.masks = List[UInt64](length=N // 64, fill=0)
            self.offsets = List[Int](capacity=N // 64)
            for i in indices:
                self.masks[i // 64] |= UInt64(1) << UInt64(i % 64)
            var prefix = 0
            for mask in self.masks:
                self.offsets.append(prefix)
                prefix += Int(pop_count(mask))
            return
        var buckets = (N // cols) if method == 1 else cols
        self.offsets = List[Int](length=buckets + 1, fill=0)
        self.keys = List[Int](length=len(indices), fill=0)
        for i in indices:
            self.offsets[(i // cols if method == 1 else i % cols) + 1] += 1
        for i in range(buckets):
            self.offsets[i + 1] += self.offsets[i]
        if method == 1:
            for i in range(len(indices)):
                self.keys[i] = indices[i] % cols
        else:
            var cursors = self.offsets.copy()
            for i in indices:
                var c = i % cols
                self.keys[cursors[c]] = i // cols
                cursors[c] += 1

    def bytes(self) -> Int:
        return (self.keys.capacity() + self.offsets.capacity() + self.masks.capacity()) * 8

    @always_inline
    def find[method: Int](self, index: Int, cols: Int) -> Int:
        comptime if method == 3:
            var mask = self.masks[index // 64]
            var bit = UInt64(1) << UInt64(index % 64)
            if not (bit & mask):
                return -1
            return self.offsets[index // 64] + Int(pop_count(mask & (bit - 1)))
        else:
            var bucket = index // cols if method == 1 else index % cols
            var key = index % cols if method == 1 else index // cols
            var start = self.offsets[bucket]
            var keys = ImmSpan(self.keys)[start:self.offsets[bucket + 1]]
            if case .some(p) = keys.binary_search_by(lambda (x: Int) {key} -> Int: x - key):
                return start + p
            return -1


@no_inline
def _find[method: Int](
    indices: List[Int], directory: _Directory, cols: Int, targets: List[Int],
) -> Int:
    var total = 0
    for target in targets:
        comptime if method == 0:
            var key = Int(target)
            if case .some(i) = ImmSpan(indices).binary_search_by(lambda (x: Int) {key} -> Int: x - key):
                total += i + 1
        else:
            total += directory.find[method](target, cols) + 1
    return total


@no_inline
def _read[V: _UnaryBatch](values: V, targets: List[Int]) raises -> Int:
    var total = 0
    for i in targets:
        total += Int(rebind[Integer](values[i]))
    return total


@no_inline
def _one(shape: List[Int], cols: Int, count: Int, pattern: Int, sample: Int) raises:
    var positions = List[Int](capacity=count)
    var values = List[Integer](capacity=count)
    var all_values = List[Integer](length=N, fill=Integer(-1))
    var targets = List[Int](capacity=QUERIES)
    for i in range(N):
        var order = _permutation(i)
        if pattern == 1:
            order = i
        elif pattern == 2:
            var tile = (i // cols // 8) * (cols // 8) + (i % cols // 8)
            order = ((tile * 587) % 1024) * 64 + (i // cols % 8) * 8 + i % 8
        if order < count:
            positions.append(i)
            values.append(Integer(1 + i % 17))
            all_values[i] = values[len(values) - 1]
    for i in range(QUERIES):
        targets.append(((i + sample * QUERIES) * 27779 + 19) & 65535)
    assert_equal(len(positions), count)
    var t = perf_counter_ns()
    var dense = Dense(all_values, shape=shape)
    var db = perf_counter_ns() - t
    t = perf_counter_ns()
    var sparse = Sparse(shape=shape, fill=-1, indices=positions, values=values)
    var sb = perf_counter_ns() - t
    t = perf_counter_ns()
    var expected = _read(dense, targets)
    var dr = perf_counter_ns() - t
    t = perf_counter_ns()
    var actual = _read(sparse, targets)
    var sr = perf_counter_ns() - t
    assert_equal(actual, expected)
    t = perf_counter_ns()
    var d = sum(dense)
    var ds = perf_counter_ns() - t
    t = perf_counter_ns()
    var s = sum(sparse)
    var ss = perf_counter_ns() - t
    assert_equal(s, d)
    ref data = sparse._data[]
    var dense_bytes = dense._owner[].list.capacity() * size_of[Integer]()
    var sparse_bytes = data.indices().capacity() * size_of[Int]() + sparse._owner[].values.capacity() * size_of[Integer]()
    print("public", sample, len(shape), cols, pattern, count, dense_bytes, sparse_bytes, db, sb, dr, sr, ds, ss)
    t = perf_counter_ns()
    var fast = sparse.with_lookup_index()
    var build_time = perf_counter_ns() - t
    t = perf_counter_ns()
    var indexed = _read(fast, targets)
    var elapsed = perf_counter_ns() - t
    assert_equal(indexed, expected)
    var bytes = 0
    if fast._data[].lookup:
        bytes = fast._data[].lookup.value()[].blocks.capacity() * 16
    print("lookup", sample, len(shape), cols, pattern, count, bytes, build_time, elapsed)
    if len(shape) != 2:
        return
    t = perf_counter_ns()
    var flat = sparse.reshape([N])
    var reshape_time = perf_counter_ns() - t
    t = perf_counter_ns()
    var row = sparse.at(0, (N // cols) // 2)
    var row_time = perf_counter_ns() - t
    t = perf_counter_ns()
    var transposed = sparse.transpose()
    var transpose_time = perf_counter_ns() - t
    t = perf_counter_ns()
    var total = sum(transposed)
    var reduce_time = perf_counter_ns() - t
    assert_equal(total, d)
    assert_equal(flat.stored_count(), count)
    assert_equal(sum(row), sum(dense.at(0, (N // cols) // 2)))
    print("views", sample, len(shape), cols, pattern, count, reshape_time, row_time, transpose_time, reduce_time)

    var checksum = 0
    comptime for method in range(4):
        t = perf_counter_ns()
        var index = _Directory(positions, cols, method)
        var build = perf_counter_ns() - t
        t = perf_counter_ns()
        var result = _find[method](positions, index, cols, targets)
        var elapsed = perf_counter_ns() - t
        comptime if method == 0:
            checksum = result
        elif method == 2:
            # A CSC slot is the column-major rank. Check the inverse
            # coordinate and presence instead of comparing row-major ranks.
            var col_rank = 0
            for target in targets:
                var p = index.find[2](target, cols)
                assert_equal(p >= 0, all_values[target] != -1)
                if p >= 0:
                    assert_equal(index.keys[p], target // cols)
                    col_rank += p + 1
            assert_equal(col_rank, result)
        else:
            assert_equal(result, checksum)
        print("index", sample, cols, pattern, count, method,
              count * 8 if method == 0 else index.bytes(), 0 if method == 0 else build, elapsed)


def main() raises:
    set_num_threads(1)
    for sample in range(8):
        for count in [64, 1024, 4096, 8192, 16384, 32768, 40960, 49152, 57344, 65536]:
            _one([256, 256], 256, count, 0, sample)
        for count in [1024, 16384]:
            _one([N], N, count, 0, sample)
            _one([16, 32, 128], 128, count, 0, sample)
            _one([16, 4096], 4096, count, 0, sample)
            _one([4096, 16], 16, count, 0, sample)
            _one([256, 256], 256, count, 1, sample)
            _one([256, 256], 256, count, 2, sample)
