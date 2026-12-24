"""One reduction driver for lifted functions and the built-in reductions.

A reduction splits a batch into lanes: the reduced axes, walked in row-major
order, for each position of the kept axes. A kernel folds a run of one lane
into a partial result, combines partial results in order and finishes the
last one; the driver handles axes, empty lanes, parallel lanes and, for
associative kernels, chunks of one long lane folded on separate threads and
combined in order.
"""

from std.memory import ArcPointer
from std.builtin.rebind import downcast
from ._layout import _FlatLayout, _axis
from ._parallel import _map_tensor, _parallel_ready, _PARALLEL_MIN
from ..common._threads import _parallel_workers
from ._tensor import _Tensor
from ._values import _Values
from .mask import Mask
from .value import Batch, _UnaryBatch
from .sparse import _Stored, _Sparse, SparseBatch, _collect_values
from ._sparse_layout import _work_count
from ._sparse_lanes import _SparseRuns, _Segment, _RunCursor
from ..common._traits import _BatchElement

# An associative reduction with fewer outputs than this splits each one into
# chunks of at least _CHUNK elements, about _TASKS chunks in all.
comptime _FEW_LANES = 64
comptime _CHUNK = 64
comptime _TASKS = 256


struct _ReduceAxes(Copyable, Movable):
    """The axes of a reduction: `axis=1` or `axis=[0, 2]`."""

    var axes: List[Int]

    @implicit
    def __init__(out self, axis: Int):
        self.axes = [axis]

    @implicit
    def __init__(out self, axes: List[Int]):
        self.axes = axes.copy()

    def __init__(out self, var *axes: Int, __list_literal__: NoneType):
        self.axes = List[Int]()
        for axis in axes:
            self.axes.append(axis)


def _layout_over(layout: _FlatLayout, axes: List[Int], offset: Int) raises -> _FlatLayout:
    """The source layout restricted to `axes`, walked in row-major order from `offset`."""
    var result = _FlatLayout([layout.shape[axis] for axis in axes])
    result.offset = offset
    for i in range(len(axes)):
        result.strides[i] = layout.strides[axes[i]]
    result.contiguous = result._is_contiguous()
    return result^


def _start(layout: _FlatLayout) -> Int:
    return 0 if layout.scalar else layout.offset


def _unravel(index: Int, shape: List[Int]) -> List[Int]:
    var coordinates = List[Int](length=len(shape), fill=0)
    var rest = index
    for j in range(len(shape)):
        var axis = len(shape) - 1 - j
        if shape[axis]:
            coordinates[axis] = rest % shape[axis]
            rest //= shape[axis]
    return coordinates^


def _failure(operation: StaticString, coordinates: List[Int], error: Error) -> Error:
    var text = String(operation, " failed at index [")
    for i in range(len(coordinates)):
        if i:
            text += ", "
        text += String(coordinates[i])
    return Error(String(text, "]: ", error))


struct _LanePlan(Copyable, Movable):
    """Partition a layout into lanes independently of the storage they address."""

    # Lane starts (kept axes, from the source offset) and in-lane offsets.
    var lanes: _FlatLayout
    var lane: _FlatLayout
    # In-lane offsets form one arithmetic run with this step, when `linear`.
    var step: Int
    var linear: Bool
    var kept: List[Int]
    var reduced: List[Int]

    def __init__(out self, layout: _FlatLayout, var kept: List[Int], var reduced: List[Int]) raises:
        self.lanes = _layout_over(layout, kept, _start(layout))
        # With no output lanes, a product of reduced extents need not fit
        # in Int. A single axis always fits and preserves its actual length.
        if not self.lanes.size and len(reduced) > 1:
            self.lane = _FlatLayout.run(0, 0, 1)
        else:
            self.lane = _layout_over(layout, reduced, 0)
        var step = self.lane.progression()
        self.linear = Bool(step)
        self.step = step.value() if step else 0
        self.kept = kept^
        self.reduced = reduced^

    @staticmethod
    def over(layout: _FlatLayout, axes: List[Int], every: Bool = False) raises -> Self:
        """Normalize axes and preserve source order within both groups."""
        var rank = len(layout.shape)
        var reduced = List[Bool](length=rank, fill=every)
        if not every:
            for axis in axes:
                var a = _axis(axis, rank)
                if reduced[a]:
                    raise Error("Cannot reduce an axis twice; list each axis once.")
                reduced[a] = True
        var kept = List[Int]()
        var summed = List[Int]()
        for i in range(rank):
            if reduced[i]:
                summed.append(i)
            else:
                kept.append(i)
        return Self(layout, kept^, summed^)

    def shape(self, keepdims: Bool) -> List[Int]:
        if not keepdims:
            return self.lanes.shape.copy()
        var shape = List[Int](length=len(self.kept) + len(self.reduced), fill=1)
        for i in range(len(self.kept)):
            shape[self.kept[i]] = self.lanes.shape[i]
        return shape^

    def accumulated(self) raises -> _FlatLayout:
        """Layout of prefixes written in contiguous runs along one axis."""
        var shape = self.shape(True)
        var axis = self.reduced[0]
        shape[axis] = self.length()
        var result = _FlatLayout(shape^)
        var stride = self.length()
        for j in range(len(self.kept)):
            var i = self.kept[len(self.kept) - 1 - j]
            result.strides[i] = stride
            stride *= result.shape[i]
        result.strides[axis] = 1
        result.contiguous = result._is_contiguous()
        return result^

    def count(self) -> Int:
        return self.lanes.size

    def length(self) -> Int:
        return self.lane.size

    @always_inline
    def base(self, j: Int) -> Int:
        return self.lanes.position(j)

    @always_inline
    def position(self, base: Int, k: Int) -> Int:
        return base + (k * self.step if self.linear else self.lane.position(k))

    def coordinates(self, j: Int, k: Int) -> List[Int]:
        """Source coordinates of element k of lane j."""
        var coordinates = List[Int](length=len(self.kept) + len(self.reduced), fill=0)
        var outer = _unravel(j, self.lanes.shape)
        var local = _unravel(k, self.lane.shape)
        for i in range(len(self.kept)):
            coordinates[self.kept[i]] = outer[i]
        for i in range(len(self.reduced)):
            coordinates[self.reduced[i]] = local[i]
        return coordinates^


trait _ReductionInputs(Movable):
    """A logical sequence, either a lane or a pair of dot operands."""

    comptime compressed: Bool = False

    def length(self) -> Int: ...

    def pieces[o: ImmOrigin, //](ref[o] self, base: Int, start: Int, end: Int) -> _RunCursor[o, Self.compressed]:
        return _RunCursor[o, Self.compressed](start, end)


@fieldwise_init
struct _Lanes[T: ImplicitlyCopyable & Deinitable, sparse: Bool = False](Copyable, _ReductionInputs):
    """The plan and its retained reader. Dot kernels supply their own operands."""

    comptime compressed = Self.sparse
    comptime Storage = (
        ArcPointer[_SparseRuns[downcast[Self.T, _BatchElement & ImplicitlyCopyable & Deinitable]]]
        if Self.compressed else NoneType if Self.T == NoneType else Mask if Self.T == Bool else ArcPointer[_Values[Self.T]]
    )
    var values: Self.Storage
    var plan: _LanePlan

    def __init__(out self, values: Batch[Self.T], var kept: List[Int], var reduced: List[Int]) raises:
        self = Self(values, _LanePlan(values._layout[], kept^, reduced^))

    def __init__(out self, values: Batch[Self.T], var plan: _LanePlan):
        self.values = rebind[Self.Storage](values._owner)
        self.plan = plan^

    def count(self) -> Int:
        comptime if Self.compressed:
            ref runs = self.values[]
            return _work_count(len(runs.indices), runs.gap, self.plan.count())
        else:
            return self.plan.count()

    def length(self) -> Int:
        return self.plan.length()

    @always_inline
    def base(self, j: Int) -> Int:
        comptime if Self.compressed:
            return j
        else:
            return self.plan.base(j)

    def coordinates(self, j: Int, k: Int) -> List[Int]:
        return self.plan.coordinates(j, k)

    # Name both possible numeric owners in the borrow below. Only the
    # selected accessor is instantiated. Mask lanes read a Bool by value.
    @always_inline
    def _dense(self) -> ref[self] _Values[Self.T]:
        return rebind[ArcPointer[_Values[Self.T]]](self.values)[]

    @always_inline
    def _sparse(self) -> ref[self] _SparseRuns[downcast[Self.T, _BatchElement & ImplicitlyCopyable & Deinitable]]:
        comptime Runs = _SparseRuns[downcast[Self.T, _BatchElement & ImplicitlyCopyable & Deinitable]]
        return rebind[ArcPointer[Runs]](self.values)[]

    @always_inline
    def at(self, base: Int, k: Int) -> ref[self.piece(base, _Segment(k, k + 1, None))] Self.T:
        comptime if Self.compressed:
            var cursor = self.pieces(base, k, k + 1)
            return self.piece(base, cursor.at(k))
        else:
            return self.piece(base, _Segment(k, k + 1, None))

    @always_inline
    def pieces[o: ImmOrigin, //](ref[o] self, base: Int, start: Int, end: Int) -> _RunCursor[o, Self.compressed]:
        comptime if Self.compressed:
            return rebind_var[_RunCursor[o, Self.compressed]](self.values[].cursor[o](base, start, end))
        else:
            return _RunCursor[o, Self.compressed](start, end)

    @always_inline
    def piece(self, base: Int, p: _Segment) -> ref[self._dense()[p.start], self._sparse().read(p.slot)] Self.T:
        comptime if Self.compressed:
            return self._sparse().read(p.slot)
        else:
            return self._dense()[self.plan.position(base, p.start)]

    @always_inline
    def value(self, base: Int, k: Int) -> Self.T:
        """An owned seed or a Boolean read directly from the mask tiles."""
        comptime if Self.T == Bool:
            return rebind[Self.T](rebind[Mask](self.values)._read(self.plan.position(base, k)))
        else:
            return self.at(base, k)


trait _LaneKernel(Copyable, Movable, Deinitable):
    """An independent result for each lane, in logical order."""

    comptime compressed: Bool = False
    comptime Element: ImplicitlyCopyable & Deinitable
    comptime Result: ImplicitlyCopyable & Deinitable

    def reduce_lane(self, lanes: _Lanes[Self.Element, Self.compressed], j: Int) raises -> Self.Result: ...


trait _Fold(_LaneKernel):
    """A kernel that can also fold runs and combine consecutive partials."""

    # Pure sums can diagnose conflicts hidden at chunk boundaries.
    comptime replay_errors: Bool = False
    comptime partition_by_runs: Bool = False
    comptime Partial: ImplicitlyCopyable & Deinitable

    def reduce_lane(self, lanes: _Lanes[Self.Element, Self.compressed], j: Int) raises -> Self.Result:
        return self.finish(self.fold(lanes, j, 0, lanes.length(), True))

    def fold(
        self, lanes: _Lanes[Self.Element, Self.compressed], j: Int, start: Int, end: Int, opening: Bool,
    ) raises -> Self.Partial:
        """Fold elements [start, end) of lane j in order. `opening` marks the
        run that starts the lane; an empty lane is one empty opening run."""
        ...

    def combine(
        self, left: Self.Partial, right: Self.Partial, lanes: _Lanes[Self.Element, Self.compressed], j: Int, k: Int,
    ) raises -> Self.Partial:
        """Combine consecutive partial results; `right` starts at element k."""
        ...

    def finish(self, var partial: Self.Partial) raises -> Self.Result:
        ...


@fieldwise_init
struct _FoldJob[K: _LaneKernel](Copyable, Movable):
    var kernel: Self.K
    var lanes: _Lanes[Self.K.Element, Self.K.compressed]
    var chunk: Int
    var chunks: Int


def _fold_lane[K: _LaneKernel](job: _FoldJob[K], j: Int) raises -> K.Result:
    return job.kernel.reduce_lane(job.lanes, j)


def _fold_chunk[K: _Fold](job: _FoldJob[K], task: Int) raises -> K.Partial:
    var j = task // job.chunks
    var c = task % job.chunks
    var start = c * job.chunk
    return job.kernel.fold(job.lanes, j, start, start + min(job.chunk, job.lanes.length() - start), c == 0)


@fieldwise_init
struct _LaneOutput[K: _LaneKernel](Movable):
    """The output shape and represented results, before field collection."""

    comptime Runs = _Lanes[Self.K.Element, Self.K.compressed].Storage if Self.K.compressed else NoneType
    var shape: List[Int]
    var runs: Self.Runs
    var result: _Tensor[Self.K.Result]


def _lane_output[K: _LaneKernel, V: _UnaryBatch](
    kernel: K, values: V, axes: List[Int], every: Bool, keepdims: Bool, associative: Bool,
) raises -> _LaneOutput[K]:
    """Plan and execute once, including when each lane returns a pair."""
    comptime assert V.Element == K.Element and K.compressed == _Sparse[V]
    comptime Reader = _Lanes[K.Element, K.compressed]
    comptime if K.compressed:
        comptime E = downcast[K.Element, _BatchElement & ImplicitlyCopyable & Deinitable]
        ref source = rebind[SparseBatch[E]](values)
        var plan = _LanePlan.over(_FlatLayout(source.shape()), axes, every)
        var shape = plan.shape(keepdims)
        var runs = ArcPointer(_SparseRuns[E](source, plan))
        var lanes = Reader(rebind_var[Reader.Storage](runs.copy()), plan^)
        return _LaneOutput[K](shape^, runs^, _run_lanes(kernel, lanes^, associative))
    else:
        ref batch = rebind[Batch[K.Element]](values)
        var plan = _LanePlan.over(batch._layout[], axes, every)
        var shape = plan.shape(keepdims)
        var lanes = Reader(batch, plan^)
        return _LaneOutput[K](shape^, None, _run_lanes(kernel, lanes^, associative))


def _reduce_lanes[K: _LaneKernel, V: _UnaryBatch](
    kernel: K, values: V, axes: List[Int], every: Bool, keepdims: Bool, associative: Bool,
) raises -> _Stored[V, K.Result]:
    """Fold the selected axes and collect a single result per lane."""
    var output = _lane_output(kernel, values, axes, every, keepdims, associative)
    comptime if K.compressed:
        comptime R = downcast[K.Result, _BatchElement & ImplicitlyCopyable & Deinitable]
        ref runs = output.runs[]
        return rebind_var[_Stored[V, K.Result]](
            _collect_values[R, 0](output.shape, runs.indices, runs.gap, output.result._owner[])
        )
    else:
        return rebind_var[_Stored[V, K.Result]](
            Batch[K.Result](_tensor=output.result).reshape(output.shape)
        )


def _reduce_pair_lanes[
    K: _Fold, V: _UnaryBatch, //, A: _BatchElement & ImplicitlyCopyable & Deinitable,
    B: _BatchElement & ImplicitlyCopyable & Deinitable,
](
    kernel: K, values: V, axes: List[Int], every: Bool, keepdims: Bool,
) raises -> Tuple[_Stored[V, A], _Stored[V, B]]:
    """Collect both fields from one fold. Each sparse field prunes against its own fill."""
    comptime assert K.Result == Tuple[A, B]
    var output = _lane_output(kernel, values, axes, every, keepdims, True)
    ref pairs = rebind[_Values[Tuple[A, B]]](output.result._owner[])
    comptime if K.compressed:
        ref runs = output.runs[]
        return (
            rebind_var[_Stored[V, A]](_collect_values[A, 0, B](output.shape, runs.indices, runs.gap, pairs)),
            rebind_var[_Stored[V, B]](_collect_values[B, 1, A](output.shape, runs.indices, runs.gap, pairs)),
        )
    else:
        var n = len(pairs)
        var a = List[A](capacity=n)
        var b = List[B](capacity=n)
        for i in range(n):
            a.append(pairs[i][0])
            b.append(pairs[i][1])
        var first = _Tensor[A](_Values[A](a^, pairs.ownership.copy()), [n])
        var second = _Tensor[B](_Values[B](b^, pairs.ownership.copy()), [n])
        return (
            rebind_var[_Stored[V, A]](Batch[A](_tensor=first).reshape(output.shape)),
            rebind_var[_Stored[V, B]](Batch[B](_tensor=second).reshape(output.shape)),
        )


def _reduce_positions[K: _Fold](kernel: K, length: Int, associative: Bool) raises -> K.Result:
    """Reduce one lane of positions that the kernel reads itself."""
    var plan = _LanePlan(_FlatLayout([length]), List[Int](), [0])
    comptime assert K.Element == NoneType and not K.compressed
    comptime Reader = _Lanes[K.Element, K.compressed]
    var lanes = Reader(rebind[Reader.Storage](None), plan^)
    return _run_lanes(kernel, lanes^, associative)._read(0)


def _run_lanes[K: _LaneKernel](kernel: K, var lanes: _Lanes[K.Element, K.compressed], associative: Bool) raises -> _Tensor[K.Result]:
    """Every lane's result, in order."""
    var count = lanes.count()
    if not count:
        return _Tensor[K.Result](List[K.Result](), [0])
    comptime if conforms_to(K, _Fold):
        if associative and lanes.plan.count() < _FEW_LANES and lanes.length() >= 2 * _CHUNK:
            # Preserve dense grouping for kernels sensitive to reassociation.
            # Only exact, round-once sums can use represented work instead.
            var chunks = min(1 + (lanes.length() - 1) // _CHUNK, 1 + (_TASKS - 1) // lanes.plan.count())
            comptime if K.compressed and K.partition_by_runs:
                var runs = lanes.values[].work(count)
                var budget = max(_PARALLEL_MIN, min(_TASKS, 16 * _parallel_workers()))
                chunks = min(chunks, 1 + (budget - 1) // count)
                chunks = min(chunks, 1 + (runs - 1) // (_CHUNK * count))
                if _parallel_ready(count * chunks):
                    return _run_chunks(kernel, lanes^, chunks)
            else:
                return _run_chunks(kernel, lanes^, chunks)
    var job = _FoldJob[K](kernel.copy(), lanes^, 0, 1)
    return _map_tensor[_fold_lane[K]](job, count)


def _run_chunks[K: _Fold](
    kernel: K, var lanes: _Lanes[K.Element, K.compressed], var chunks: Int,
) raises -> _Tensor[K.Result]:
    var length = lanes.length()
    # Subtract before dividing so an Int.max sparse extent is valid.
    var chunk = 1 + (length - 1) // chunks
    chunks = 1 + (length - 1) // chunk
    var job = _FoldJob[K](kernel.copy(), lanes^, chunk, chunks)
    comptime if K.replay_errors:
        try:
            return _combine_chunks(job)
        except error:
            # A later chunk can fail before an earlier boundary is merged.
            # Replay the pure folds in logical order only on failure, using
            # the retained job. Keep the original error if no lane fails.
            for j in range(job.lanes.count()):
                _ = _fold_lane(job, j)
            raise error^
    else:
        return _combine_chunks(job)


def _combine_chunks[K: _Fold](job: _FoldJob[K]) raises -> _Tensor[K.Result]:
    ref kernel = job.kernel
    var count = job.lanes.count()
    var chunks = job.chunks
    var parts = _map_tensor[_fold_chunk[K]](job, count * chunks)
    var results = List[K.Result](capacity=count)
    for j in range(count):
        var partial = parts._read(j * chunks)
        for c in range(1, chunks):
            partial = kernel.combine(partial, parts._read(j * chunks + c), job.lanes, j, c * job.chunk)
        results.append(kernel.finish(partial^))
    return _Tensor[K.Result](results^, [count])
