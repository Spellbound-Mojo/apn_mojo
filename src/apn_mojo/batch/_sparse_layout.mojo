"""Row-major sparse coordinates, optional rank lookup and shared views."""

from std.bit import pop_count
from std.builtin.builtin_slice import StridedSlice
from std.memory import ArcPointer
from std.sys import size_of
from ..common._sizes import _checked_count
from ._layout import _FlatLayout, _axis, _select_axis
from ._slices import _Selection
from .shape_errors import shape_size


def _first_gap(indices: List[Int], size: Int) -> Int:
    if len(indices) == size:
        return size
    var gap = 0
    while gap < len(indices) and indices[gap] == gap:
        gap += 1
    return gap


# Evaluate a fill once, at its first logical occurrence. Inserting this
# call shifts only the later exceptions. With no fill, gap == size and
# neither conversion shifts any slot.
@always_inline
def _work_count(stored: Int, gap: Int, size: Int) -> Int:
    return stored + Int(gap < size)


@always_inline
def _work_index(slot: Int, gap: Int) -> Int:
    return slot + Int(slot >= gap)


@always_inline
def _work_slot(index: Int, gap: Int) -> Optional[Int]:
    if index == gap:
        return None
    return index - Int(index > gap)


@fieldwise_init
struct _Points(Movable):
    """Slots, when present, address the original values directly."""

    var indices: List[Int]
    var slots: List[Int]


@fieldwise_init
struct _Block(ImplicitlyCopyable):
    var bits: UInt64
    var before: Int


struct _Lookup(Movable):
    """One bit per logical position and a prefix count per word."""

    var blocks: List[_Block]

    def __init__(out self, count: Int, indices: List[Int]) raises:
        self.blocks = List[_Block](
            length=_checked_count(count, size_of[_Block]()), fill=_Block(0, 0)
        )
        for at in indices:
            self.blocks[at // 64].bits |= UInt64(1) << UInt64(at % 64)
        var before = 0
        for i in range(count):
            self.blocks[i].before = before
            before += Int(pop_count(self.blocks[i].bits))

    def find(self, at: Int) -> Optional[Int]:
        ref block = self.blocks[at // 64]
        var bit = UInt64(1) << UInt64(at % 64)
        if not (block.bits & bit):
            return None
        return block.before + Int(pop_count(block.bits & (bit - 1)))


def _lower_bound(indices: List[Int], target: Int) -> Int:
    """Insertion position, including when the target is absent."""
    var lo = 0
    var hi = len(indices)
    while lo < hi:
        var mid = lo + (hi - lo) // 2
        if indices[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    return lo


def _ordered_positions(order: _FlatLayout, indices: List[Int]) raises -> List[Tuple[Int, Int]]:
    """Order source slots by their positions after an axis permutation."""
    var count = _checked_count(len(indices), size_of[Tuple[Int, Int]]())
    # Sorted input visits each column in row order. Scatter directly into
    # column ranges only when the scratch space is bounded by stored count.
    if len(order.shape) == 2 and order.strides[0] == 1 and order.shape[1] <= count:
        var rows = order.shape[0]
        var cols = order.shape[1]
        var cursor = List[Int](length=cols, fill=0)
        for at in indices:
            cursor[at % cols] += 1
        var before = 0
        for col in range(cols):
            var n = cursor[col]
            cursor[col] = before
            before += n
        var result = List[Tuple[Int, Int]](length=count, fill=(0, 0))
        for i in range(count):
            var at = indices[i]
            var c = at % cols
            result[cursor[c]] = (c * rows + at // cols, i)
            cursor[c] += 1
        return result^
    var keys = List[Tuple[Int, Int]](capacity=count)
    for i in range(len(indices)):
        keys.append((order.position(indices[i]), i))
    if not order.contiguous:
        sort(keys[:])
    return keys^


struct _Exceptions(Movable):
    """Coordinates shared by numeric batches and masks. No reference to parent views."""

    var shape: List[Int]
    var size: Int
    var points: ArcPointer[_Points]
    var gap: Int
    var lookup: Optional[ArcPointer[_Lookup]]

    def __init__(
        out self, var shape: List[Int], size: Int, var indices: List[Int], var slots: List[Int] = List[Int](),
    ):
        self.shape = shape^
        self.size = size
        self.gap = _first_gap(indices, size)
        self.points = ArcPointer(_Points(indices^, slots^))
        self.lookup = None

    def __init__(out self, *, source: Self, var shape: List[Int]):
        self.shape = shape^
        self.size = source.size
        self.points = source.points
        self.gap = source.gap
        self.lookup = source.lookup

    @always_inline
    def indices(self) -> ref[self] List[Int]:
        return self.points[].indices

    @always_inline
    def slot(self, i: Int) -> Int:
        ref slots = self.points[].slots
        return slots[i] if len(slots) else i

    def find(self, target: Int) -> Optional[Int]:
        if self.gap == self.size:
            return target
        if self.lookup:
            return self.lookup.value()[].find(target)
        return ImmSpan(self.indices()).binary_search_by(lambda (at: Int) {target} -> Int: at - target)

    def indexed(self) raises -> Self:
        var result = Self(source=self, shape=self.shape.copy())
        # Keep lookup auxiliary space bounded by the existing flat indices.
        # Empty and fully explicit inputs never need a directory.
        var blocks = self.size // 64 + Int(self.size % 64 != 0)
        if not self.lookup and self.gap < self.size and blocks <= len(self.indices()) // 2:
            result.lookup = ArcPointer(_Lookup(blocks, self.indices()))
        return result^

    def reshaped(self, shape: List[Int]) raises -> Self:
        _ = shape_size(shape, expected=self.size)
        return Self(source=self, shape=shape.copy())

    def _project[values: Bool](
        self, var shape: List[Int], size: Int, keys: List[Tuple[Int, Int]],
    ) -> Self:
        var indices = List[Int](capacity=len(keys))
        var slots = List[Int]()
        comptime if values:
            slots.reserve(len(keys))
        for key in keys:
            indices.append(key[0])
            comptime if values:
                slots.append(self.slot(key[1]))
        return Self(shape^, size, indices^, slots^)

    def transposed[values: Bool](self, axes: List[Int]) raises -> Self:
        var layout = _FlatLayout(self.shape.copy()).transposed(axes)
        if layout.contiguous:
            return Self(source=self, shape=layout.shape.copy())
        # Map input positions to output positions using the inverse permutation.
        var inverse = List[Int](length=len(axes), fill=0)
        for i in range(len(axes)):
            inverse[_axis(axes[i], len(axes))] = i
        var order = _FlatLayout(layout.shape.copy()).permuted(inverse)
        var keys = _ordered_positions(order, self.indices())
        return self._project[values](layout.shape.copy(), self.size, keys)

    def reversed_axes[values: Bool](self) raises -> Self:
        var axes = List[Int]()
        for i in range(len(self.shape)):
            axes.append(len(self.shape) - i - 1)
        return self.transposed[values](axes)

    def at[values: Bool](self, axis: Int, index: Int) raises -> Self:
        var selected = _select_axis(ImmSpan(self.shape), axis, index)
        var width = self.shape[selected.axis]
        var axis_index = selected.axis
        var size = selected.size
        var s = _Selection(selected.index, 1, 1)
        return self._select[values](selected^.take_shape(), size, width, axis_index, s)

    def sliced[values: Bool](self, axis: Int, selection: StridedSlice) raises -> Self:
        var a = _axis(axis, len(self.shape))
        var s = _Selection(self.shape[a], selection)
        var shape = self.shape.copy()
        shape[a] = s.count
        var size = shape_size(shape)
        return self._select[values](shape^, size, self.shape[a], a, s)

    def flat_slice[values: Bool](self, selection: StridedSlice) raises -> Self:
        var s = _Selection(self.size, selection)
        return self._select[values]([s.count], s.count, self.size, len(self.shape), s)

    def _select[values: Bool](
        self, var shape: List[Int], size: Int, width: Int, axis: Int, s: _Selection,
    ) raises -> Self:
        if not size:
            return Self(shape^, 0, List[Int]())
        if size == self.size and (s.step == 1 or width == 1):
            return Self(source=self, shape=shape^)
        var inner = 1
        for i in range(axis + 1, len(self.shape)):
            inner *= self.shape[i]
        ref indices = self.indices()
        var first = 0
        var end = len(indices)
        # A leading-axis or flat interval needs only two binary searches.
        if inner * width == self.size:
            var last = s.index(s.count - 1)
            first = _lower_bound(indices, min(s.start, last) * inner)
            end = _lower_bound(indices, (max(s.start, last) + 1) * inner)
        var keys = List[Tuple[Int, Int]]()
        # A flat reversal is monotone in the opposite traversal order.
        # Axis slices with inner blocks still need the general permutation.
        var reverse = s.step < 0 and inner == 1 and width == self.size
        for offset in range(end - first):
            var i = end - 1 - offset if reverse else first + offset
            var at = indices[i]
            var row = at // inner
            var delta = row % width - s.start
            if delta % s.step != 0:
                continue
            var coordinate = delta // s.step
            if coordinate < 0 or coordinate >= s.count:
                continue
            var mapped = (row // width * s.count + coordinate) * inner + at % inner
            _ = _checked_count(len(keys) + 1, size_of[Tuple[Int, Int]]())
            keys.append((mapped, i))
        if s.step < 0 and not reverse:
            sort(keys[:])
        return self._project[values](shape^, size, keys)
