"""Group stored positions into ordered lanes without visiting implicit axes."""

from std.sys import size_of
from ..common._sizes import _checked_count, _checked_sum
from ..common._traits import _BatchElement
from ._lanes import _LanePlan
from ._layout import _FlatLayout
from ._sparse_layout import _ordered_positions
from .sparse import SparseBatch


@fieldwise_init
struct _Segment(ImplicitlyCopyable):
    """A half-open run of fill values or one slot in the original batch."""

    var start: Int
    var end: Int
    var slot: Optional[Int]

    def compare(self, k: Int) -> Int:
        return -1 if self.end <= k else 1 if k < self.start else 0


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
    var segments: List[_Segment]

    def __init__(out self, source: SparseBatch[Self.T], plan: _LanePlan) raises:
        self.source = source
        # Keep one addressable fill for borrowed reads. Fully explicit and
        # empty inputs have no fill segments, so the placeholder is never read.
        self.fill = source.fill_value().or_else(Self.T._placeholder())
        self.indices = List[Int]()
        self.gap = 0
        self.offsets = [0]
        ref positions = source._data[].indices()
        var count = len(positions)
        # Every stored position requires at least one segment.
        self.segments = List[_Segment](capacity=_checked_count(count, size_of[_Segment]()))
        var keys = _lane_order(plan, positions)
        var direct = not len(keys)
        var width = plan.length()
        var i = 0
        # Insert one representative at the first missing output, in order.
        # No lane is invented when the output is empty or fully represented.
        var scheduled_fill = False
        while i < count or (not scheduled_fill and self.gap < plan.count()):
            var j = plan.count()
            if i < count:
                j = (positions[i] if direct else keys[i][0]) // width
            if not scheduled_fill and j > self.gap:
                j = self.gap
                scheduled_fill = True
            else:
                self.indices.append(j)
                if j == self.gap:
                    self.gap += 1
            var k = 0
            var base = j * width
            while i < count:
                var at = (positions[i] if direct else keys[i][0]) - base
                if at >= width:
                    break
                if k < at:
                    self.append(k, at, None)
                self.append(at, at + 1, i if direct else keys[i][1])
                k = at + 1
                i += 1
            if k < width:
                self.append(k, width, None)
            self.offsets.append(len(self.segments))

    def append(mut self, start: Int, end: Int, slot: Optional[Int]) raises:
        _ = _checked_count(_checked_sum(len(self.segments), 1), size_of[_Segment]())
        self.segments.append(_Segment(start, end, slot))

    def locate(self, j: Int, k: Int) -> Int:
        """Locate a valid position for ordered traversal or a chunk boundary."""
        var start = self.offsets[j]
        var runs = ImmSpan(self.segments)[start:self.offsets[j + 1]]
        return start + runs.binary_search_by(lambda (s: _Segment) {k} -> Int: s.compare(k)).value()

    def read(self, piece: Int) -> ref[self] Self.T:
        if case .some(i) = self.segments[piece].slot:
            return self.source._read(i)
        return self.fill
