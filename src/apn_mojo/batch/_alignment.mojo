"""Merge sparse coordinates in logical order without walking implicit runs."""

from std.collections import Array
from std.sys import size_of
from ..common._sizes import _checked_count, _checked_sum
from ._parallel import _ElementErrors
from ._sparse_layout import _first_gap, _work_slot
from .mapping import _flat_failure
from .shape_errors import shape_size


# A catalog function has at most four mapped arguments. Slots are relative
# to the original operand, even when a singleton axis is repeated.
struct _AlignedSlots(ImplicitlyCopyable):
    var columns: Array[Int, 4]

    def __init__(out self):
        self.columns = Array[Int, 4](fill=-1)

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


def _expand(
    shape: List[Int], indices: List[Int], target: List[Int],
) raises -> List[_Position]:
    """Expand one singleton axis at a time, from the innermost axis out.

    Entries with the same prefix form a contiguous block. Repeat the block
    in order, then advance to the next represented prefix. All intermediate
    products are bounded by the checked, nonempty output size.
    """
    var positions = List[_Position](capacity=len(indices))
    for i in range(len(indices)):
        positions.append(_Position(indices[i], i))
    var inner = 1
    for i in range(len(target)):
        var width = target[len(target) - 1 - i]
        if width > 1 and (i >= len(shape) or shape[len(shape) - 1 - i] == 1):
            var expanded = List[_Position](capacity=_checked_count(len(positions) * width, size_of[_Position]()))
            var start = 0
            while start < len(positions):
                var group = positions[start].index // inner
                var end = start + 1
                while end < len(positions) and positions[end].index // inner == group:
                    end += 1
                for repeat in range(width):
                    var shift = (group * (width - 1) + repeat) * inner
                    for k in range(start, end):
                        expanded.append(_Position(positions[k].index + shift, positions[k].slot))
                start = end
            positions = expanded^
        inner *= width
    return positions^


struct _Alignment(Copyable, _ElementErrors):
    """One row per distinct exception. A missing operand slot reads its fill."""

    var shape: List[Int]
    var size: Int
    var indices: List[Int]
    var slots: List[_AlignedSlots]
    var gap: Int
    var expansion: Int

    def __init__(out self, var shape: List[Int]) raises:
        self.size = shape_size(shape)
        self.shape = shape^
        self.indices = List[Int]()
        self.slots = List[_AlignedSlots]()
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
        _ = _checked_count(count, size_of[_AlignedSlots]())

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
                self.slots = List[_AlignedSlots](length=len(indices), fill=_AlignedSlots())
                self.gap = _first_gap(indices, size)
            for i in range(len(indices)):
                self.slots[i].columns[column] = i
            return
        var expanded = List[_Position]()
        if self.size != size:
            expanded = _expand(shape, indices, self.shape)
        var count = len(expanded) if len(expanded) else len(indices)
        var capacity = min(self.size, _checked_sum(len(self.indices), count))
        _ = _checked_count(capacity, size_of[_AlignedSlots]())
        var merged = List[Int](capacity=capacity)
        var rows = List[_AlignedSlots](capacity=capacity)
        var i = 0
        var j = 0
        self.gap = 0
        while i < len(self.indices) or j < count:
            var left = self.indices[i] if i < len(self.indices) else self.size
            var right = self.size
            var slot = j
            if j < count:
                if len(expanded):
                    right = expanded[j].index
                    slot = expanded[j].slot
                else:
                    right = indices[j]
            var at = min(left, right)
            var row = _AlignedSlots()
            if at == left:
                row = self.slots[i].copy()
                i += 1
            if at == right:
                row.columns[column] = slot
                j += 1
            merged.append(at)
            rows.append(row^)
            if at == self.gap:
                self.gap += 1
        self.indices = merged^
        self.slots = rows^

    def failure(self, index: Int, var error: Error) -> Error:
        return _sparse_failure(index, self.gap, self.indices, self.shape, error)

    def repeated(self, index: Int) -> Error:
        return self.failure(index, Error("Inconsistent worker failure. Mapped functions must be pure."))
