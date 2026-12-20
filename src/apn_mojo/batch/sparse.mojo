"""Immutable sparse batches with an arbitrary scalar fill and sorted exceptions."""

from std.memory import ArcPointer
from std.sys import size_of
from ..common._sizes import _checked_count, _checked_sum
from ..common._traits import _BatchElement
from ._families import _family_of
from ._layout import _index, _FlatLayout
from ._parallel import _ElementErrors, _IndexedKernel, _execute_values
from .mapping import _Context, _flat_failure, _scalar_argument, _without_context
from ._values import _Values
from .shape_errors import shape_size
from .value import Batch, _coordinates


struct _Entries[T: _BatchElement & ImplicitlyCopyable & Deinitable](Movable):
    """Only the builder mutates these lists. Published copies share them."""

    var shape: List[Int]
    var size: Int
    var indices: List[Int]
    var values: List[Self.T]
    var fill: Optional[Self.T]
    var gap: Int

    def __init__(out self, var shape: List[Int], fill: Optional[Self.T]) raises:
        comptime family = _family_of[Self.T]()
        comptime assert family >= 0
        self.size = shape_size(shape)
        self.shape = shape^
        self.indices = List[Int]()
        self.values = List[Self.T]()
        self.fill = fill
        self.gap = 0

    def append(mut self, index: Int, value: Self.T) raises:
        """Append an already validated, increasing position."""
        if self.fill and value.same_representation(self.fill.value()):
            return
        _ = _checked_count(_checked_sum(len(self.indices), 1), max(size_of[Int](), size_of[Self.T]()))
        self.indices.append(index)
        self.values.append(value)
        if index == self.gap:
            self.gap += 1


struct SparseBatch[T: _BatchElement & ImplicitlyCopyable & Deinitable](ImplicitlyCopyable, Sized):
    """A tensor storing one fill value and the positions that differ from it.

    Positions are zero-based flat indices in row-major order. A single
    index selects a flat position. Multiple indices select one coordinate
    per axis. Copies share immutable storage. Only `to_dense` allocates
    storage for the whole shape.

    Parameters:
        T: A numeric Batch element type.
    """

    var _data: ArcPointer[_Entries[Self.T]]

    def __init__(out self, *, var _entries: _Entries[Self.T]):
        if _entries.gap == _entries.size:
            _entries.fill = None
        self._data = ArcPointer(_entries^)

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
        for i in range(len(indices)):
            var at = indices[i]
            if at < 0 or at >= data.size:
                raise Error("Sparse index outside the logical shape.")
            if at <= previous:
                raise Error("Sparse indices must be strictly increasing.")
            previous = at
            data.append(at, values[i])
        self = Self(_entries=data^)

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
        """
        var data = _Entries[Self.T](source.shape(), fill)
        for i in range(len(source)):
            data.append(i, source[i])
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
        return len(self._data[].indices)

    def fill_value(self) -> Optional[Self.T]:
        """The value represented by omitted positions.

        Returns:
            The fill, or None when every position is stored or the shape is empty.
        """
        return self._data[].fill

    def indices(self) -> List[Int]:
        """The explicit positions.

        Returns:
            A copy of the sorted row-major indices.
        """
        return self._data[].indices.copy()

    def values(self) -> List[Self.T]:
        """The explicit entries.

        Returns:
            A copy of the values in the same order as `indices()`.
        """
        return self._data[].values.copy()

    def __getitem__(self, index: Int) raises -> Self.T:
        var target = _index(index, len(self))
        ref data = self._data[]
        var slot = ImmSpan(data.indices).binary_search_by(lambda (at: Int) {target} -> Int: at - target)
        if case .some(i) = slot:
            return data.values[i]
        return data.fill.value()

    def __getitem__(self, *indices: Int) raises -> Self.T:
        var coordinates = List[Int](capacity=len(indices))
        for i in range(len(indices)):
            coordinates.append(indices[i])
        return self[_coordinates(self._data[].shape, coordinates)]

    def __getitem__(self, empty: Tuple[]) raises -> Self.T:
        if self.ndim() != 0:
            raise Error("Empty coordinates require a rank-zero sparse batch.")
        return self[0]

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
        if not self.ndim():
            return Batch[Self.T](self[0])
        var result = List[Self.T](capacity=data.size)
        var next_entry = 0
        for i in range(data.size):
            if next_entry < len(data.indices) and data.indices[next_entry] == i:
                result.append(data.values[next_entry])
                next_entry += 1
            else:
                result.append(data.fill.value())
        return Batch[Self.T](_owner=ArcPointer(_Values(result^)), _layout=_FlatLayout(self.shape()))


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
        var logical = index if index <= data.gap else data.indices[index - 1]
        return _flat_failure(logical, error, data.shape)

    def repeated(self, index: Int) -> Error:
        return self.failure(index, Error("Inconsistent worker failure. Mapped functions must be pure."))


def _apply[
    E: _BatchElement & ImplicitlyCopyable & Deinitable, T: ImplicitlyCopyable & Deinitable,
    C: ImplicitlyCopyable & Deinitable, R: _BatchElement & ImplicitlyCopyable & Deinitable,
    function: def(T, /, *, context: C) raises thin -> R,
](job: _SparseCall[E, C], index: Int) raises -> R:
    ref data = job.source._data[]
    if index == data.gap:
        return function(_scalar_argument[T](data.fill.value()), context=job.context)
    ref value = data.values[index if index < data.gap else index - 1]
    comptime if T == E:
        return function(rebind[T](value), context=job.context)
    else:
        return function(_scalar_argument[T](value), context=job.context)


def _map[
    E: _BatchElement & ImplicitlyCopyable & Deinitable, T: ImplicitlyCopyable & Deinitable,
    C: ImplicitlyCopyable & Deinitable, R: _BatchElement & ImplicitlyCopyable & Deinitable,
    function: def(T, /, *, context: C) raises thin -> R,
](source: SparseBatch[E], context: C) raises -> SparseBatch[R]:
    var job = _SparseCall[E, C](source, context)
    ref data = source._data[]
    var count = len(data.indices) + Int(data.gap < data.size)
    var mapped = _execute_values[_IndexedKernel[_apply[E, T, C, R, function]]](job, count, job)
    var fill = Optional[R]()
    if data.gap < data.size:
        fill = mapped[data.gap]
    var out_data = _Entries[R](source.shape(), fill)
    for i in range(len(data.indices)):
        out_data.append(data.indices[i], mapped[i if i < data.gap else i + 1])
    return SparseBatch[R](_entries=out_data^)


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
    """
    return _map[E, T, Bool, R, _without_context[T, R, function]](source, False)


def sparse_map[
    E: _BatchElement & ImplicitlyCopyable & Deinitable, T: ImplicitlyCopyable & Deinitable,
    C: ImplicitlyCopyable & Deinitable & Defaultable,
    R: _BatchElement & ImplicitlyCopyable & Deinitable, //,
    function: def(T, /, *, context: C) raises thin -> R,
](source: SparseBatch[E], *, context: C = C()) raises -> SparseBatch[R] where _Context[C]:
    """Apply a pure unary function such as `float.sin` with its scalar context."""
    return _map[E, T, C, R, function](source, context)
