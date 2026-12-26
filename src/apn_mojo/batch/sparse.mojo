"""Immutable sparse batches with an arbitrary scalar fill and sorted exceptions."""

from std.memory import ArcPointer
from std.builtin.builtin_slice import StridedSlice, ContiguousSlice
from std.builtin.rebind import downcast
from std.sys import size_of
from ..common._sizes import _checked_count, _checked_sum
from ..common._traits import _BatchElement, _MapArgument
from ._families import _family_of
from ._layout import _index, _FlatLayout, _BroadcastPlan
from ._alignment import _Alignment, _AlignedSlots, _Expansion, _expanded_count, _sparse_failure
from ._parallel import _ElementErrors, _ElementKernel, _IndexedKernel, _execute_values
from .mapping import _Context, _scalar_argument, _without_context
from ._values import _Values
from .shape_errors import shape_size
from .value import Batch, _UnaryBatch, _coordinates, _set_formats
from ..float.context import FloatFormat
from .sparse_mask import SparseMask, _check_position
from ._sparse_layout import _Exceptions, _work_count, _work_index, _work_slot
from ..float.value import Float
from ..complex.value import Complex


comptime _Sparse[V: AnyType] = conforms_to(V, _UnaryBatch) and not conforms_to(V, _MapArgument)
comptime _Stored[V: _UnaryBatch, R: ImplicitlyCopyable & Deinitable] = (
    SparseBatch[downcast[R, _BatchElement & ImplicitlyCopyable & Deinitable]] if _Sparse[V] else Batch[R]
)


# Imported container metadata is independent of the mathematical fill.
# Most sparse batches never allocate this record.
comptime _Defaults = Optional[ArcPointer[Tuple[FloatFormat, FloatFormat]]]


struct _Entries[T: _BatchElement & ImplicitlyCopyable & Deinitable](Movable):
    """Only the builder mutates these lists. Published copies share them."""

    var shape: List[Int]
    var size: Int
    var indices: List[Int]
    var values: List[Self.T]
    var fill: Optional[Self.T]

    def __init__(out self, var shape: List[Int], fill: Optional[Self.T]) raises:
        comptime family = _family_of[Self.T]()
        comptime assert family >= 0
        self.size = shape_size(shape)
        self.shape = shape^
        self.indices = List[Int]()
        self.values = List[Self.T]()
        self.fill = fill

    def reserve(mut self, retained: Int) raises:
        _ = _checked_count(retained, max(size_of[Int](), size_of[Self.T]()))
        self.indices.reserve(retained)
        self.values.reserve(retained)

    def append(mut self, index: Int, value: Self.T) raises:
        """Append an already validated, increasing position."""
        if self.fill and value.same_representation(self.fill.value()):
            return
        _ = _checked_count(_checked_sum(len(self.indices), 1), max(size_of[Int](), size_of[Self.T]()))
        self.indices.append(index)
        self.values.append(value)

    def finish(deinit self, defaults: _Defaults) -> Tuple[ArcPointer[_Exceptions], ArcPointer[_Payload[Self.T]]]:
        var layout = ArcPointer(_Exceptions(self.shape^, self.size, self.indices^))
        var payload = ArcPointer(_Payload[Self.T](self.values^, self.fill^, defaults))
        return (layout, payload)


@fieldwise_init
struct _Payload[T: ImplicitlyCopyable & Deinitable](Movable):
    var values: List[Self.T]
    var fill: Optional[Self.T]
    var defaults: _Defaults


struct SparseBatch[T: _BatchElement & ImplicitlyCopyable & Deinitable](_UnaryBatch, Sized):
    """A tensor storing one fill value and the positions that differ from it.

    Positions are zero-based flat indices in row-major order. A single
    index selects a flat position. Multiple indices select one coordinate
    per axis. Copies share immutable storage. Named math operations
    align sparse inputs on trailing axes and preserve sparse storage.
    A same-shape SparseMask selects a flat sparse vector. Built-in sums,
    exact products and extrema return scalars or sparse axis results.

    Parameters:
        T: A numeric Batch element type.

    Examples:
        ```mojo
        from apn_mojo import Batch, Float, SparseBatch, exp

        var sp = SparseBatch[Float].from_dense(Batch[Float]([0, 0, 0]), fill=Float(0))
        var shifted = exp(value=sp)
        print(shifted.fill_value().value(), shifted.stored_count())  # => 1.0 0
        ```
    """

    comptime Element = Self.T

    var _data: ArcPointer[_Exceptions]
    var _owner: ArcPointer[_Payload[Self.T]]

    def __init__(out self, *, var _entries: _Entries[Self.T], _defaults: _Defaults = None):
        if len(_entries.indices) == _entries.size:
            _entries.fill = None
        var layout, payload = _entries^.finish(_defaults)
        self._data = layout^
        self._owner = payload^

    def _view(self, var layout: _Exceptions) -> Self:
        var result = self
        if not layout.size and len(self):
            # Empty views need only the independent format metadata.
            result._owner = ArcPointer(_Payload[Self.T](List[Self.T](), None, self._owner[].defaults))
        result._data = ArcPointer(layout^)
        return result

    @always_inline
    def _read(self, slot: Int) -> ref[self._owner[].values[slot]] Self.T:
        """Borrow the original payload, including through a composed view."""
        return self._owner[].values[self._data[].slot(slot)]

    def __init__(
        out self, *, shape: List[Int], fill: Self.T,
        indices: List[Int] = List[Int](), values: List[Self.T] = List[Self.T](),
    ) raises:
        """Build a sparse batch from sorted exceptions to a fill.

        Args:
            shape: Dimensions in axis order. An empty list means rank zero.
            fill: The value at every position omitted from indices.
            indices: Strictly increasing nonnegative flat positions.
            values: Absolute values at the supplied positions. Entries that
                match the fill in representation are removed.

        Raises:
            For invalid shapes, positions, counts or storage sizes.
        """
        if len(indices) != len(values):
            raise Error("Supply one value per sparse index.")
        var data = _Entries[Self.T](shape.copy(), fill)
        var previous = -1
        var retained = 0
        for i in range(len(indices)):
            _check_position(indices[i], previous, data.size)
            previous = indices[i]
            retained += Int(not values[i].same_representation(fill))
        # Reserve after validation and pruning. Geometric growth can otherwise
        # almost double the space of a published exception list.
        data.reserve(retained)
        for i in range(len(indices)):
            if retained == len(indices) or not values[i].same_representation(fill):
                data.indices.append(indices[i])
                data.values.append(values[i])
        self = Self(_entries=data^)

    def is_zero(self) raises -> SparseMask where Self.T == Float or Self.T == Complex:
        """Test which elements are zero.

        Returns:
            A sparse Boolean mask of the same shape, including the implicit positions.

        Raises:
            If storage for the mapped entries exceeds the addressable size.
        """
        comptime if Self.T == Complex:
            return sparse_map[Complex.is_zero](self)
        else:
            return sparse_map[Float.is_zero](self)

    def is_finite(self) raises -> SparseMask where Self.T == Float or Self.T == Complex:
        """Test which elements are finite.

        Returns:
            A sparse Boolean mask of the same shape, including the implicit positions.

        Raises:
            If storage for the mapped entries exceeds the addressable size.
        """
        comptime if Self.T == Complex:
            return sparse_map[Complex.is_finite](self)
        else:
            return sparse_map[Float.is_finite](self)

    def is_infinite(self) raises -> SparseMask where Self.T == Float or Self.T == Complex:
        """Test which elements are infinite.

        Returns:
            A sparse Boolean mask of the same shape, including the implicit positions.

        Raises:
            If storage for the mapped entries exceeds the addressable size.
        """
        comptime if Self.T == Complex:
            return sparse_map[Complex.is_infinite](self)
        else:
            return sparse_map[Float.is_infinite](self)

    def is_nan(self) raises -> SparseMask where Self.T == Float or Self.T == Complex:
        """Test which elements are NaN.

        Returns:
            A sparse Boolean mask of the same shape, including the implicit positions.

        Raises:
            If storage for the mapped entries exceeds the addressable size.
        """
        comptime if Self.T == Complex:
            return sparse_map[Complex.is_nan](self)
        else:
            return sparse_map[Float.is_nan](self)

    def signbit(self) raises -> SparseMask where Self.T == Float:
        """Find elements with the sign bit set, including negative zero.

        Returns:
            A sparse Boolean mask of the same shape, including the implicit positions.

        Raises:
            If storage for the mapped entries exceeds the addressable size.
        """
        return sparse_map[Float.signbit](self)

    @staticmethod
    def from_dense(source: Batch[Self.T], *, fill: Self.T) raises -> Self:
        """Compress a batch in logical order, including a strided view.

        Args:
            source: The dense batch.
            fill: The exact representation to omit.

        Returns:
            A sparse batch with the same shape and elements.

        Raises:
            On a checked size error.

        Examples:
            ```mojo
            from apn_mojo import Batch, Integer, SparseBatch

            var sp = SparseBatch[Integer].from_dense(Batch[Integer]([0, 7, 0, 9]), fill=Integer(0))
            print(sp.stored_count(), sp[1])  # => 2 7
            ```
        """
        var data = _Entries[Self.T](source.shape(), fill)
        for i in range(len(source)):
            data.append(i, source[i])
        comptime if Self.T == Float or Self.T == Complex:
            return Self(_entries=data^, _defaults=ArcPointer((source._real_format, source._imag_format)))
        else:
            return Self(_entries=data^)

    def shape(self) -> List[Int]:
        """The logical shape.

        Returns:
            An independent list of dimensions.
        """
        return self._data[].shape.copy()

    def ndim(self) -> Int:
        """The rank.

        Returns:
            The number of axes.
        """
        return len(self._data[].shape)

    def __len__(self) -> Int:
        return self._data[].size

    def size(self) -> Int:
        """The number of logical elements.

        Returns:
            The product of the dimensions, including implicit elements.
        """
        return len(self)

    def stored_count(self) -> Int:
        """The space used for explicit elements.

        Returns:
            The number of stored exceptions, including any explicit zeros.
        """
        return len(self._data[].indices())

    def fill_value(self) -> Optional[Self.T]:
        """The value represented by omitted positions.

        Returns:
            The fill, or None when every position is stored or the shape is empty.
        """
        if self.stored_count() == self.size():
            return None
        return self._owner[].fill

    def indices(self) -> List[Int]:
        """The explicit positions.

        Returns:
            A copy of the sorted row-major indices.
        """
        return self._data[].indices().copy()

    def values(self) -> List[Self.T]:
        """The explicit entries.

        Returns:
            A copy of the values in the same order as `indices()`.
        """
        var result = List[Self.T](capacity=self.stored_count())
        for i in range(self.stored_count()):
            result.append(self._read(i))
        return result^

    def __getitem__(self, mask: SparseMask) raises -> Self:
        """Select a flat vector in row-major order with an equal-shape mask."""
        ref data = self._data[]
        ref choices = mask._data[]
        if data.shape != choices.shape:
            raise Error("Sparse mask shape must match the batch shape.")
        var selected = _Entries[Self.T]([mask.count()], self._owner[].fill)
        var j = 0
        for i in range(len(data.indices())):
            var at = data.indices()[i]
            while j < len(choices.indices()) and choices.indices()[j] < at:
                j += 1
            var flipped = j < len(choices.indices()) and choices.indices()[j] == at
            if mask._fill != flipped:
                # j counts earlier flips. With a true fill they are exclusions.
                selected.append(at - j if mask._fill else j, self._read(i))
        return Self(_entries=selected^, _defaults=self._owner[].defaults)

    def reshape(self, shape: List[Int]) raises -> Self:
        """Change dimensions without changing size or copying positions.

        Args:
            shape: Nonnegative dimensions with the original element count.

        Returns:
            A sparse batch sharing the positions and any lookup index.

        Raises:
            If a dimension is negative, the size overflows or the element count changes.
        """
        return self._view(self._data[].reshaped(shape))

    def transpose(self, axes: List[Int]) raises -> Self:
        """Permute the axes in logical order.

        Args:
            axes: Source axis for each result axis. Negative axes count from the end.

        Returns:
            A sparse batch with the permuted shape and row-major positions.

        Raises:
            If the axes do not form a permutation or the position lists are too large.
        """
        return self._view(self._data[].transposed[True](axes))

    def transpose(self) raises -> Self:
        """Reverse the order of the axes.

        Returns:
            A sparse batch with reversed dimensions and row-major positions.

        Raises:
            If the position lists exceed addressable storage.
        """
        return self._view(self._data[].reversed_axes[True]())

    def at(self, axis: Int, index: Int) raises -> Self:
        """Select one index along an axis and drop that axis.

        Args:
            axis: Dimension to remove. Negative axes count from the end.
            index: Selected position, counting from the end for a negative index.

        Returns:
            A sparse batch of rank one less, including rank zero for a vector.

        Raises:
            If the axis or index is out of bounds or the position lists are too large.
        """
        return self._view(self._data[].at[True](axis, index))

    def slice(
        self, axis: Int, start: Optional[Int] = None,
        stop: Optional[Int] = None, step: Int = 1,
    ) raises -> Self:
        """Slice one axis with Python bounds, keeping rank.

        Args:
            axis: Dimension to slice. Negative axes count from the end.
            start: Inclusive starting position, defaulting to the first in traversal order.
            stop: Exclusive bound, defaulting to the end in traversal order.
            step: Nonzero stride. A negative stride reverses traversal.

        Returns:
            A sparse batch with the selected positions along this axis.

        Raises:
            If the axis is invalid, the step is zero or the position lists are too large.
        """
        return self._view(self._data[].sliced[True](axis, StridedSlice(start, stop, step)))

    def with_lookup_index(self) raises -> Self:
        """Accelerate repeated point reads with a bounded bitmap index.

        Returns:
            A snapshot sharing the sorted positions. Binary search remains
            in use if the bitmap would exceed the flat coordinate bytes.
            A reshape preserves the index. Reordering positions drops it.

        Raises:
            If the index exceeds addressable storage.
        """
        return self._view(self._data[].indexed())

    def __getitem__(self, selection: StridedSlice) raises -> Self:
        """A flat row-major slice as a sparse vector."""
        return self._view(self._data[].flat_slice[True](selection))

    def __getitem__(self, selection: ContiguousSlice) raises -> Self:
        return self[StridedSlice(selection.start, selection.end, 1)]

    def __getitem__(self, index: Int) raises -> Self.T:
        var target = _index(index, len(self))
        ref data = self._data[]
        var slot = data.find(target)
        if case .some(i) = slot:
            return self._read(i)
        return self._owner[].fill.value()

    def __getitem__(self, *indices: Int) raises -> Self.T:
        var coordinates = List[Int](capacity=len(indices))
        for i in range(len(indices)):
            coordinates.append(indices[i])
        return self[_coordinates(self._data[].shape, coordinates)]

    def __getitem__(self, empty: Tuple[]) raises -> Self.T:
        if self.ndim() != 0:
            raise Error("Empty coordinates require a rank-zero sparse batch.")
        return self[0]

    def broadcast_to(self, shape: List[Int], *, max_stored: Int) raises -> Self:
        """Repeat singleton axes into a checked target shape.

        Args:
            shape: Desired dimensions, aligned on trailing axes.
            max_stored: Maximum total number of output exceptions, checked before expansion.

        Returns:
            A sparse batch with the same fill and the requested shape.

        Raises:
            If the target is invalid, incompatible or exceeds the storage limit.
        """
        ref data = self._data[]
        var target = _BroadcastPlan(data.shape, shape)
        if target.shape != shape:
            raise Error("Cannot broadcast to a smaller sparse shape.")
        var count = _expanded_count(data.size, target.size, len(data.indices()))
        if count > max_stored:
            raise Error("Sparse broadcast exceeds max_stored.")
        if data.shape == shape:
            return self
        _ = _checked_count(count, max(size_of[Self.T](), 2 * size_of[Int]()))
        var result = _Entries[Self.T](shape.copy(), self._owner[].fill)
        if count:
            result.reserve(count)
            var expansion = _Expansion(data.shape, shape)
            for _ in range(count):
                var at = expansion.next(data.indices())
                result.append(at.index, self._read(at.slot))
        return Self(_entries=result^, _defaults=self._owner[].defaults)

    def to_dense(self, *, max_elements: Optional[Int] = None) raises -> Batch[Self.T]:
        """Materialize all logical positions in row-major order.

        Args:
            max_elements: Optional upper bound on the number of elements to allocate.

        Returns:
            A dense batch of the same shape.

        Raises:
            If the requested size exceeds the limit or addressable storage.
        """
        ref data = self._data[]
        if max_elements and data.size > max_elements.value():
            raise Error("Sparse materialization exceeds max_elements.")
        _ = _checked_count(data.size, size_of[Self.T]())
        if not self.ndim() and not self._owner[].defaults:
            return Batch[Self.T](self[0])
        var result = List[Self.T](capacity=data.size)
        var next_entry = 0
        for i in range(data.size):
            if next_entry < len(data.indices()) and data.indices()[next_entry] == i:
                result.append(self._read(next_entry))
                next_entry += 1
            else:
                result.append(self._owner[].fill.value())
        var dense = Batch[Self.T](_owner=ArcPointer(_Values(result^)), _layout=_FlatLayout(self.shape()))
        if case .some(formats) = self._owner[].defaults:
            _set_formats(dense, formats[][0], formats[][1])
        return dense^


@fieldwise_init
struct _SparseCall[
    E: _BatchElement & ImplicitlyCopyable & Deinitable,
    C: ImplicitlyCopyable & Deinitable,
](ImplicitlyCopyable, _ElementErrors):
    """Insert one call for the fill at the first missing logical position.

    Before the first gap each work index is its own logical position.
    After it each call reads the preceding slot in the exception lists.
    Thus the executor's first failure is also the first logical failure.
    """

    var source: SparseBatch[Self.E]
    var context: Self.C

    def failure(self, index: Int, var error: Error) -> Error:
        ref data = self.source._data[]
        return _sparse_failure(index, data.gap, data.indices(), data.shape, error)

    def repeated(self, index: Int) -> Error:
        return self.failure(index, Error("Inconsistent worker failure. Mapped functions must be pure."))


def _apply[
    E: _BatchElement & ImplicitlyCopyable & Deinitable, T: ImplicitlyCopyable & Deinitable,
    C: ImplicitlyCopyable & Deinitable, R: ImplicitlyCopyable & Deinitable,
    function: def(T, /, *, context: C) raises thin -> R,
](job: _SparseCall[E, C], index: Int) raises -> R:
    ref data = job.source._data[]
    var slot = _work_slot(index, data.gap)
    if not slot:
        return function(_scalar_argument[T](job.source._owner[].fill.value()), context=job.context)
    ref value = job.source._read(slot.value())
    comptime if T == E:
        return function(rebind[T](value), context=job.context)
    else:
        return function(_scalar_argument[T](value), context=job.context)


def _map[
    E: _BatchElement & ImplicitlyCopyable & Deinitable, T: ImplicitlyCopyable & Deinitable,
    C: ImplicitlyCopyable & Deinitable, R: ImplicitlyCopyable & Deinitable,
    function: def(T, /, *, context: C) raises thin -> R,
](source: SparseBatch[E], context: C) raises -> _Values[R]:
    var job = _SparseCall[E, C](source, context)
    ref data = source._data[]
    var count = _work_count(len(data.indices()), data.gap, data.size)
    return _execute_values[_IndexedKernel[_apply[E, T, C, R, function]]](job, count, job)


def _component[
    V: ImplicitlyCopyable & Deinitable, //, R: _BatchElement & ImplicitlyCopyable & Deinitable, field: Int,
    Other: ImplicitlyCopyable & Deinitable = R,
](ref value: V) -> ref[value] R:
    comptime if V == R:
        comptime assert field == 0
        return rebind[R](value)
    else:
        comptime Pair = Tuple[R, Other] if field == 0 else Tuple[Other, R]
        comptime assert V == Pair
        return rebind[R](rebind[Pair](value)[field])


def _append_block[
    V: ImplicitlyCopyable & Deinitable, R: _BatchElement & ImplicitlyCopyable & Deinitable, //, field: Int,
    Other: ImplicitlyCopyable & Deinitable = R,
](
    mut out_data: _Entries[R], indices: List[Int], gap: Int, start: Int, mapped: _Values[V],
    *, skip: Int = 0,
) raises:
    """Translate bounds past the fill, skipping any processed exceptions."""
    var end = start + len(mapped)
    if start == 0 and gap == out_data.size:
        # Without a fill every mapped value is retained.
        out_data.reserve(len(indices))
    if start <= gap < end:
        out_data.fill = _component[R, field, Other](mapped[gap - start])
    var first = start - Int(start > gap) + skip
    var stop = end - Int(end > gap)
    for i in range(first, stop):
        out_data.append(indices[i], _component[R, field, Other](mapped[_work_index(i, gap) - start]))


def _collect_values[
    V: ImplicitlyCopyable & Deinitable, //, R: _BatchElement & ImplicitlyCopyable & Deinitable, field: Int,
    Other: ImplicitlyCopyable & Deinitable = R,
](shape: List[Int], indices: List[Int], gap: Int, mapped: _Values[V]) raises -> SparseBatch[R]:
    var out_data = _Entries[R](shape.copy(), None)
    _append_block[field, Other](out_data, indices, gap, 0, mapped)
    return SparseBatch[R](_entries=out_data^)


comptime _NumericResult[R: _BatchElement & ImplicitlyCopyable & Deinitable, pair: Bool] = (
    Tuple[SparseBatch[R], SparseBatch[R]] if pair else SparseBatch[R]
)


# Keep the kernel specialization out of the collector. A block and any
# diagnostic replay use the same callback with (job, errors, start, length).
comptime _BlockEvaluator[
    J: Copyable & Deinitable, E: _ElementErrors, V: ImplicitlyCopyable & Deinitable,
] = def(J, E, Int, Int, /) raises thin -> _Values[V]


def _evaluate_block[K: _ElementKernel, E: _ElementErrors](
    job: K.Job, errors: E, start: Int, length: Int, /,
) raises -> _Values[K.Element]:
    return _execute_values[K](job, length, errors, start=start)


def _late_fill[J: Copyable & Deinitable, E: _ElementErrors, V: ImplicitlyCopyable & Deinitable](
    job: J, errors: E, gap: Int, limit: Int,
    evaluate: _BlockEvaluator[J, E, V],
) raises -> V:
    """Evaluate a pure fill once without keeping its whole prefix alive.

    A failing fill must yield to an earlier error. Run just the prefix in
    that case, discarding each successful block before visiting the next.
    """
    try:
        var mapped = evaluate(job, errors, gap, 1)
        return mapped[0]
    except error:
        for start in range(0, gap, limit):
            _ = evaluate(job, errors, start, min(limit, gap - start))
        raise error^


def _flush_prefix[R: _BatchElement & ImplicitlyCopyable & Deinitable](
    mut out_data: _Entries[R], mut blocks: List[List[R]], indices: List[Int], count: Int,
) raises:
    """Move the retained prefix into the final lists with one allocation each."""
    # With a majority retained, the input length costs less than twice the
    # known output. On an earlier prune, match normal list growth instead.
    var capacity = len(indices)
    if count <= capacity // 2:
        capacity = 1
        while capacity < count:
            capacity *= 2
    out_data.reserve(capacity)
    out_data.indices.extend(ImmSpan(indices)[:count])
    for var block in blocks^:
        out_data.values.extend(block^)
    blocks = List[List[R]]()


def _retain_prefix[R: _BatchElement & ImplicitlyCopyable & Deinitable](
    mut out_data: _Entries[R], mut blocks: List[List[R]], indices: List[Int],
    gap: Int, start: Int, var mapped: _Values[R],
) raises:
    """Keep whole scalar blocks only while every exception survives pruning."""
    var end = start + len(mapped)
    var has_fill = start <= gap < end
    if has_fill:
        out_data.fill = mapped[gap - start]
    for j in range(len(mapped)):
        if start + j != gap and mapped[j].same_representation(out_data.fill.value()):
            # Every earlier exception survived. Copy their coordinates once
            # and resume normal pruning just past this first rejected slot.
            var first = start - Int(start > gap)
            var rejected = start + j - Int(start + j > gap)
            if rejected:
                _flush_prefix(out_data, blocks, indices, rejected)
                for i in range(first, rejected):
                    out_data.values.append(mapped[_work_index(i, gap) - start])
            _append_block[0](out_data, indices, gap, start, mapped, skip=rejected - first + 1)
            return
    # These values are all part of the output. Transfer ownership instead
    # of copying each number and then releasing the original on its worker.
    var block = mapped^.take_list()
    if has_fill:
        _ = block.pop(gap - start)
    if start == 0 and len(block) == len(indices):
        # Every exception survived in one block, already in view order.
        out_data.indices = indices.copy()
        out_data.values = block^
        return
    if start == 0 and block.capacity() >= len(indices):
        # Removing the fill can leave room for the last exception. Keep
        # the value buffer and publish only the positions already retained.
        out_data.values = block^
        _flush_prefix(out_data, blocks, indices, len(out_data.values))
        return
    blocks.append(block^)
    var retained = end - Int(end > gap)
    if retained > len(indices) // 2:
        _flush_prefix(out_data, blocks, indices, retained)


def _map_blocks[
    R: _BatchElement & ImplicitlyCopyable & Deinitable, pair: Bool, J: Copyable & Deinitable,
    E: _ElementErrors, V: ImplicitlyCopyable & Deinitable,
](
    job: J, errors: E, shape: List[Int], size: Int, indices: List[Int], gap: Int,
    evaluate: _BlockEvaluator[J, E, V],
) raises -> _NumericResult[R, pair]:
    """Collect independent outputs from one evaluation of each block.

    Limit inline staging to 1 MiB. Scalar payloads, final exception lists
    and any coordinate alignment are separate from this budget.
    """
    comptime limit = max(1, 1_048_576 // size_of[V]())
    var count = _work_count(len(indices), gap, size)
    var first = _Entries[R](shape.copy(), None)
    var second: Optional[_Entries[R]] = None
    comptime if pair:
        second = _Entries[R](shape.copy(), None)
    # Ordinarily the first block includes the fill. If a long explicit
    # prefix precedes it, fetch the fill and skip its slot in the loop.
    var late = limit <= gap < size
    if late:
        var fill = _late_fill(job, errors, gap, limit, evaluate)
        first.fill = _component[R, 0](fill)
        comptime if pair:
            second.value().fill = _component[R, 1](fill)
    var prefix = List[List[R]]()
    var start = 0
    while start < count:
        var stop = gap if late and start < gap else count
        var length = min(stop - start, limit)
        var mapped = evaluate(job, errors, start, length)
        comptime if pair:
            _append_block[0](first, indices, gap, start, mapped)
            _append_block[1](second.value(), indices, gap, start, mapped)
        else:
            if (start == 0 and gap < size and count > 1) or len(prefix):
                _retain_prefix(first, prefix, indices, gap, start, rebind_var[_Values[R]](mapped^))
            else:
                _append_block[0](first, indices, gap, start, mapped)
        start += length
        if late and start == gap:
            start += 1
    comptime if pair:
        return (SparseBatch[R](_entries=first^), SparseBatch[R](_entries=second.take()))
    else:
        return SparseBatch[R](_entries=first^)


def _map_numeric[
    E: _BatchElement & ImplicitlyCopyable & Deinitable, T: ImplicitlyCopyable & Deinitable,
    C: ImplicitlyCopyable & Deinitable, R: _BatchElement & ImplicitlyCopyable & Deinitable,
    pair: Bool,
    function: def(T, /, *, context: C) raises thin -> (Tuple[R, R] if pair else R),
](source: SparseBatch[E], context: C) raises -> _NumericResult[R, pair]:
    comptime V = Tuple[R, R] if pair else R
    var job = _SparseCall[E, C](source, context)
    ref data = source._data[]
    comptime K = _IndexedKernel[_apply[E, T, C, V, function]]
    return _map_blocks[R, pair](
        job, job, data.shape, data.size, data.indices(), data.gap, _evaluate_block[K, type_of(job)],
    )


@always_inline
def _apply_aligned[
    shared: Bool, width: Int, C: ImplicitlyCopyable & Deinitable, R: _BatchElement & ImplicitlyCopyable & Deinitable,
    function: def(_AlignedSlots[width], /, *, context: C) raises thin -> R,
](job: Tuple[_Alignment[width], C], index: Int) raises -> R:
    ref plan = job[0]
    if case .some(slot) = _work_slot(index, plan.gap):
        comptime if shared:
            return function(_AlignedSlots[width](slot), context=job[1])
        else:
            return function(plan.slots[slot], context=job[1])
    return function(_AlignedSlots[width](), context=job[1])


def _evaluate_aligned[
    width: Int, C: ImplicitlyCopyable & Deinitable, R: _BatchElement & ImplicitlyCopyable & Deinitable,
    function: def(_AlignedSlots[width], /, *, context: C) raises thin -> R,
](job: Tuple[_Alignment[width], C], plan: _Alignment[width], start: Int, length: Int, /) raises -> _Values[R]:
    comptime Shared = _IndexedKernel[_apply_aligned[True, width, C, R, function]]
    comptime Merged = _IndexedKernel[_apply_aligned[False, width, C, R, function]]
    if plan.shared:
        return _execute_values[Shared](job, length, plan, start=start)
    return _execute_values[Merged](job, length, plan, start=start)


def _map_aligned[
    width: Int, C: ImplicitlyCopyable & Deinitable, R: _BatchElement & ImplicitlyCopyable & Deinitable, //,
    function: def(_AlignedSlots[width], /, *, context: C) raises thin -> R,
](var alignment: _Alignment[width], context: C) raises -> SparseBatch[R]:
    var job = (alignment^, context)
    ref plan = job[0]
    comptime evaluate = _evaluate_aligned[width, C, R, function]
    return _map_blocks[R, False](
        job, plan, plan.shape, plan.size, plan.indices(), plan.gap, evaluate,
    )


def sparse_map[
    E: _BatchElement & ImplicitlyCopyable & Deinitable, T: ImplicitlyCopyable & Deinitable,
    R: _BatchElement & ImplicitlyCopyable & Deinitable, //,
    function: def(T) raises thin -> R,
](source: SparseBatch[E]) raises -> SparseBatch[R]:
    """Apply a pure scalar function to a sparse batch of any rank.

    The fill is evaluated once at the first omitted coordinate, when one
    exists. A failed call may be repeated for diagnostics. Results matching
    the new fill in representation are omitted.

    Parameters:
        E: The input element family, inferred.
        T: The scalar function's argument type, inferred.
        R: The scalar result family, inferred.
        function: A unary scalar function, such as `integer.abs`.

    Args:
        source: The sparse batch.

    Returns:
        A sparse batch of the same shape.

    Raises:
        On a checked size error or the earliest failing logical element.

    Examples:
        ```mojo
        from apn_mojo import Batch, Integer, SparseBatch, integer, sparse_map

        var sp = SparseBatch[Integer].from_dense(Batch[Integer]([0, -5, 0, 3]), fill=Integer(0))
        var mapped = sparse_map[integer.abs](sp)
        print(mapped.to_dense())  # => [0, 5, 0, 3]
        ```
    """
    return _map_numeric[E, T, Bool, R, False, _without_context[T, R, function]](source, False)


def sparse_map[
    E: _BatchElement & ImplicitlyCopyable & Deinitable, T: ImplicitlyCopyable & Deinitable,
    C: ImplicitlyCopyable & Deinitable & Defaultable,
    R: _BatchElement & ImplicitlyCopyable & Deinitable, //,
    function: def(T, /, *, context: C) raises thin -> R,
](source: SparseBatch[E], *, context: C = C()) raises -> SparseBatch[R] where _Context[C]:
    """Apply a pure unary function such as `float.sin` with its scalar context."""
    return _map_numeric[E, T, C, R, False, function](source, context)


def sparse_map[
    E: _BatchElement & ImplicitlyCopyable & Deinitable, T: ImplicitlyCopyable & Deinitable,
    R: _BatchElement & ImplicitlyCopyable & Deinitable, //,
    function: def(T) raises thin -> Tuple[R, R],
](source: SparseBatch[E]) raises -> Tuple[SparseBatch[R], SparseBatch[R]]:
    """Map a scalar pair once per work item and compress the results independently."""
    comptime Pair = Tuple[R, R]
    return _map_numeric[E, T, Bool, R, True, _without_context[T, Pair, function]](source, False)


def sparse_map[
    E: _BatchElement & ImplicitlyCopyable & Deinitable, T: ImplicitlyCopyable & Deinitable,
    C: ImplicitlyCopyable & Deinitable & Defaultable,
    R: _BatchElement & ImplicitlyCopyable & Deinitable, //,
    function: def(T, /, *, context: C) raises thin -> Tuple[R, R],
](source: SparseBatch[E], *, context: C = C()) raises -> Tuple[SparseBatch[R], SparseBatch[R]] where _Context[C]:
    """Map a scalar pair such as float.sin_cos using the supplied scalar context."""
    return _map_numeric[E, T, C, R, True, function](source, context)


def _collect_mask[E: _BatchElement & ImplicitlyCopyable & Deinitable, //](
    source: SparseBatch[E], mapped: _Values[Bool],
) raises -> SparseMask:
    ref data = source._data[]
    # A fully explicit input needs no extra call. Use False as the encoding
    # default in that case, even when there are no positions.
    var fill = mapped[data.gap] if data.gap < data.size else False
    var indices = List[Int]()
    for i in range(len(data.indices())):
        if mapped[_work_index(i, data.gap)] != fill:
            _ = _checked_count(_checked_sum(len(indices), 1), size_of[Int]())
            indices.append(data.indices()[i])
    return SparseMask(_exceptions=_Exceptions(source.shape(), data.size, indices^), fill=fill)


def sparse_map[
    E: _BatchElement & ImplicitlyCopyable & Deinitable, T: ImplicitlyCopyable & Deinitable, //,
    function: def(T) raises thin -> Bool,
](source: SparseBatch[E]) raises -> SparseMask:
    """Lift a pure predicate over the same ordered work as numeric callbacks."""
    return _collect_mask(source, _map[E, T, Bool, Bool, _without_context[T, Bool, function]](source, False))


def sparse_map[
    E: _BatchElement & ImplicitlyCopyable & Deinitable, T: ImplicitlyCopyable & Deinitable,
    C: ImplicitlyCopyable & Deinitable & Defaultable, //,
    function: def(T, /, *, context: C) raises thin -> Bool,
](source: SparseBatch[E], *, context: C = C()) raises -> SparseMask where _Context[C]:
    """Lift a predicate with its scalar context."""
    return _collect_mask(source, _map[E, T, C, Bool, function](source, context))
