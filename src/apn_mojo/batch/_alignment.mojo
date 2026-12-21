"""Merge sparse coordinates in logical order without walking implicit runs."""

from std.collections import Array
from std.sys import size_of
from ..common._sizes import _checked_count, _checked_sum
from ._parallel import _ElementErrors
from ._sparse_layout import _first_gap, _work_slot
from .mapping import _flat_failure
from .shape_errors import shape_size


# One column per sparse operand, in argument order. A slot indexes the
# original operand even when a singleton axis repeats.
struct _AlignedSlots[width: Int](ImplicitlyCopyable):
    var columns: Array[Int, Self.width]

    def __init__(out self):
        self.columns = Array[Int, Self.width](fill=-1)

    def __init__(out self, *, copy: Self):
        self.columns = copy.columns.copy()


@fieldwise_init
struct _Position(ImplicitlyCopyable):
    var index: Int
    var slot: Int


def _sparse_failure(
    index: Int, gap: Int, indices: List[Int], shape: List[Int], error: Error,
) -> Error:
    """Undo the representative fill slot inserted at the first implicit position."""
    if case .some(slot) = _work_slot(index, gap):
        return _flat_failure(indices[slot], error, shape)
    return _flat_failure(gap, error, shape)


def _expanded_count(size: Int, target_size: Int, stored: Int) -> Int:
    # After a successful broadcast, size divides the nonempty target and
    # stored <= size. The product therefore fits whenever the shape fits.
    return 0 if target_size == 0 else stored * (target_size // size)


struct _Repeat(Movable):
    """One expanded axis. A group spans `inner` source positions."""
    var inner: Int
    var stride: Int
    var width: Int
    var first: Int
    var stop: Int
    var remaining: Int
    var shift: Int

    def __init__(out self, inner: Int, stride: Int, width: Int):
        self.inner = inner
        self.stride = stride
        self.width = width
        self.first = 0
        self.stop = 0
        self.remaining = 0
        self.shift = 0


struct _Expansion(Movable):
    """Stream a checked nonempty broadcast in row-major order.

    A singleton repeats the sorted exceptions in each source group. The
    innermost repetition finishes first. Rewinding an outer group restarts
    only the axes inside it. No expanded coordinate list is needed.
    """
    var axes: List[_Repeat]
    var slot: Int
    var shift: Int

    def __init__(out self, shape: List[Int], target: List[Int]):
        self.axes = List[_Repeat]()
        self.slot = 0
        self.shift = 0
        var inner = 1
        var stride = 1
        for i in range(len(target)):
            var width = target[len(target) - 1 - i]
            var source = shape[len(shape) - 1 - i] if i < len(shape) else 1
            if width > 1 and source == 1:
                self.axes.append(_Repeat(inner, stride, width))
            inner *= source
            stride *= width

    def _advance(mut self, indices: List[Int], at: Int):
        # Carry past exhausted axes until a group can repeat or a new
        # source group begins. An empty gap may skip many groups at once.
        var reset = 0
        while reset < len(self.axes):
            ref axis = self.axes[reset]
            if at < axis.stop:
                break
            if axis.remaining:
                axis.remaining -= 1
                self.slot = axis.first
                axis.shift += axis.stride
                self.shift += axis.stride
                break
            self.shift -= axis.shift
            reset += 1
        for i in range(reset):
            ref axis = self.axes[i]
            var group = indices[self.slot] // axis.inner
            axis.first = self.slot
            axis.stop = (group + 1) * axis.inner
            axis.remaining = axis.width - 1
            axis.shift = group * axis.remaining * axis.stride
            self.shift += axis.shift

    @always_inline
    def next(mut self, indices: List[Int]) -> _Position:
        """Called exactly _expanded_count times for the same indices."""
        var at = indices[self.slot] if self.slot < len(indices) else Int.max
        if len(self.axes) and at >= self.axes[0].stop:
            self._advance(indices, at)
        var slot = self.slot
        self.slot += 1
        return _Position(indices[slot] + self.shift, slot)


struct _Alignment[width: Int](Copyable, _ElementErrors):
    """One row per distinct exception. A missing operand slot reads its fill."""

    comptime Row = _AlignedSlots[Self.width]

    var shape: List[Int]
    var size: Int
    var indices: List[Int]
    var slots: List[Self.Row]
    var gap: Int
    var expansion: Int

    def __init__(out self, var shape: List[Int]) raises:
        self.size = shape_size(shape)
        self.shape = shape^
        self.indices = List[Int]()
        self.slots = List[Self.Row]()
        self.gap = 0
        self.expansion = 0

    def check(mut self, size: Int, stored: Int) raises:
        """Preflight every operand before allocating any expanded coordinates."""
        var count = _expanded_count(size, self.size, stored)
        if count > stored:
            self.expansion = _checked_sum(self.expansion, count - stored)
            if self.expansion > 1_000_000:
                raise Error(
                    "Sparse broadcast exceeds 1000000 additional stored positions."
                    " Expand explicitly with broadcast_to(..., max_stored=...)."
                )
        _ = _checked_count(count, size_of[Self.Row]())

    def merge(
        mut self, column: Int, shape: List[Int], size: Int, indices: List[Int],
    ) raises:
        """Merge a sorted operand into the union, preserving original argument order."""
        if not self.size or not len(indices):
            return
        # Seed the union from the first unexpanded operand. Later operands
        # with these positions can populate their columns in place.
        if self.size == size and (not len(self.indices) or self.indices == indices):
            if not len(self.indices):
                self.indices = indices.copy()
                self.slots = List[Self.Row](length=len(indices), fill=Self.Row())
                self.gap = _first_gap(indices, size)
            for i in range(len(indices)):
                self.slots[i].columns[column] = i
            return
        var count = _expanded_count(size, self.size, len(indices))
        var capacity = min(self.size, _checked_sum(len(self.indices), count))
        _ = _checked_count(capacity, size_of[Self.Row]())
        var merged = List[Int](capacity=capacity)
        var rows = List[Self.Row](capacity=capacity)
        var expansion = _Expansion(shape, self.shape)
        var i = 0
        for _ in range(count):
            var at = expansion.next(indices)
            while i < len(self.indices) and self.indices[i] < at.index:
                merged.append(self.indices[i])
                rows.append(self.slots[i])
                i += 1
            var row = Self.Row()
            if i < len(self.indices) and self.indices[i] == at.index:
                row = self.slots[i].copy()
                i += 1
            row.columns[column] = at.slot
            merged.append(at.index)
            rows.append(row^)
        for j in range(i, len(self.indices)):
            merged.append(self.indices[j])
            rows.append(self.slots[j])
        self.gap = _first_gap(merged, self.size)
        self.indices = merged^
        self.slots = rows^

    def failure(self, index: Int, var error: Error) -> Error:
        return _sparse_failure(index, self.gap, self.indices, self.shape, error)

    def repeated(self, index: Int) -> Error:
        return self.failure(index, Error("Inconsistent worker failure. Mapped functions must be pure."))
