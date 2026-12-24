"""Group stored positions into ordered lanes without visiting implicit axes."""

from ..common._traits import _BatchElement
from ._lanes import _LanePlan
from ._layout import _FlatLayout
from ._sparse_layout import _first_gap, _ordered_positions, _work_slot
from .sparse import SparseBatch


@fieldwise_init
struct _Segment(ImplicitlyCopyable):
    """A half-open run of fill values or one slot in the original batch."""

    var start: Int
    var end: Int
    var slot: Optional[Int]


struct _RunCursor[origin: ImmOrigin, sparse: Bool](ImplicitlyCopyable, Iterable, IterableOwned, Iterator):
    """One traversal over [start, end). All storage is borrowed from the lane."""

    comptime Element = _Segment
    comptime IteratorType[
        iterable_mut: Bool, //, iterable_origin: Origin[mut=iterable_mut]
    ]: Iterator = Self
    comptime IteratorOwnedType: Iterator = Self

    var current: _Segment
    var positions: Optional[ImmPointer[List[Int], Self.origin]]
    var keys: Optional[ImmPointer[List[Tuple[Int, Int]], Self.origin]]
    var next: Int
    var stop: Int
    var base: Int
    var end: Int

    def __init__(out self, start: Int, end: Int):
        self.current = _Segment(start, start, None)
        self.positions = None
        self.keys = None
        self.next = 0
        self.stop = 0
        self.base = 0
        self.end = end

    @always_inline
    def position(self, i: Int) -> Int:
        return self.keys.value()[][i][0] if self.keys else self.positions.value()[][i]

    @always_inline
    def at(mut self, index: Int) -> _Segment:
        """Ordered leaves may skip positions only within the current fill."""
        comptime if Self.sparse:
            if index < self.current.end:
                return self.current
            var i = self.next
            var at = min(self.end, self.position(i) - self.base) if i < self.stop else self.end
            if index < at:
                self.current = _Segment(index, at, None)
            else:
                var slot = self.keys.value()[][i][1] if self.keys else i
                self.current = _Segment(index, index + 1, slot)
                self.next += 1
        else:
            self.current = _Segment(index, index + 1, None)
        return self.current

    def __iter__(ref self) -> Self:
        return self

    def __iter__(var self) -> Self:
        return self^

    @always_inline
    def __next__(mut self) raises StopIteration -> _Segment:
        var start = self.current.end
        if start >= self.end:
            raise StopIteration()
        return self.at(start)

    def bounds(self) -> Tuple[Int, Optional[Int]]:
        return 0, Optional(self.end - self.current.end)


def _lane_order(plan: _LanePlan, indices: List[Int]) raises -> List[Tuple[Int, Int]]:
    """Only build a permutation when the source is not already in lane order."""
    if not len(indices) or plan.count() == 1:
        return List[Tuple[Int, Int]]()
    # Invert the kept-then-reduced permutation. The resulting view maps
    # original flat coordinates to lane * length + in-lane position.
    var shape = plan.lanes.shape.copy()
    shape.extend(plan.lane.shape.copy())
    var inverse = List[Int](length=len(shape), fill=0)
    for i in range(len(plan.kept)):
        inverse[plan.kept[i]] = i
    for i in range(len(plan.reduced)):
        inverse[plan.reduced[i]] = len(plan.kept) + i
    var order = _FlatLayout(shape^).permuted(inverse)
    if order.contiguous:
        return List[Tuple[Int, Int]]()
    return _ordered_positions(order, indices)


struct _SparseRuns[T: _BatchElement & ImplicitlyCopyable & Deinitable](Movable):
    """Only represented lanes and the first all-fill lane require work."""

    var source: SparseBatch[Self.T]
    var fill: Self.T
    var indices: List[Int]
    var gap: Int
    var offsets: List[Int]
    var keys: List[Tuple[Int, Int]]
    var width: Int

    def __init__(out self, source: SparseBatch[Self.T], plan: _LanePlan) raises:
        self.source = source
        self.fill = source.fill_value().or_else(Self.T._placeholder())
        self.width = plan.length()
        self.indices = List[Int]()
        self.offsets = List[Int]()
        ref positions = source._data[].indices()
        self.keys = _lane_order(plan, positions)
        var count = len(positions)
        # One lane is already sorted, even through a composed sparse view.
        if plan.count() == 1 and count:
            self.indices.append(0)
            self.offsets.append(0)
        else:
            var boundary = 0
            for i in range(count):
                var at = positions[i] if not len(self.keys) else self.keys[i][0]
                if at >= boundary:
                    var lane = at // self.width
                    self.indices.append(lane)
                    self.offsets.append(i)
                    boundary = (lane + 1) * self.width
        self.offsets.append(count)
        self.gap = _first_gap(self.indices, plan.count())

    @always_inline
    def read(self, slot: Optional[Int]) -> ref[self.source._read(0), self.fill] Self.T:
        if case .some(i) = slot:
            return self.source._read(i)
        return self.fill

    def work(self, lanes: Int) -> Int:
        """Each scheduled lane has at most one more gap than stored positions."""
        var count = self.source.stored_count()
        return count + min(count + lanes, len(self.source) - count)

    def _ordered_keys(self) -> ref[self] List[Tuple[Int, Int]]:
        return self.keys

    def _positions(self) -> ref[self] List[Int]:
        return self.source._data[].indices()

    def cursor[o: ImmOrigin](ref[o] self, j: Int, start: Int, end: Int) -> _RunCursor[o, True]:
        """Only a partial chunk starting inside a lane needs a search."""
        var result = _RunCursor[o, True](start, end)
        if case .some(slot) = _work_slot(j, self.gap):
            # Borrow the selected list. Each lookup borrows its element locally.
            if len(self.keys):
                result.keys = Pointer(to=self._ordered_keys())
            else:
                result.positions = Pointer(to=self._positions())
            result.base = self.indices[slot] * self.width
            result.next = self.offsets[slot]
            result.stop = self.offsets[slot + 1]
            if start:
                var hi = result.stop
                while result.next < hi:
                    var mid = result.next + (hi - result.next) // 2
                    if result.position(mid) < result.base + start:
                        result.next = mid + 1
                    else:
                        hi = mid
        return result^
