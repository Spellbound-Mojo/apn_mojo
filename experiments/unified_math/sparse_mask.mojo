"""Boolean sparse output. Every stored position is the opposite of the fill."""

from std.memory import ArcPointer
from std.sys import size_of
from ..common._sizes import _checked_count, _checked_sum
from ._layout import _index
from .mask import Mask
from .shape_errors import shape_size
from .value import _coordinates


def _check_position(at: Int, previous: Int, size: Int) raises:
    if at < 0 or at >= size:
        raise Error("Sparse index outside the logical shape.")
    if at <= previous:
        raise Error("Sparse indices must be strictly increasing.")


@fieldwise_init
struct _Exceptions(Movable):
    var shape: List[Int]
    var size: Int
    var indices: List[Int]


struct SparseMask(ImplicitlyCopyable, Sized):
    """A Boolean fill and the sorted flat positions that invert it."""

    var _data: ArcPointer[_Exceptions]
    var _fill: Bool

    def __init__(out self, *, shape: List[Int], fill: Bool, indices: List[Int] = List[Int]()) raises:
        """Each index is an exception to the fill. The positions must increase."""
        var size = shape_size(shape)
        _ = _checked_count(len(indices), size_of[Int]())
        var previous = -1
        for at in indices:
            _check_position(at, previous, size)
            previous = at
        self._data = ArcPointer(_Exceptions(shape.copy(), size, indices.copy()))
        self._fill = fill

    def __init__(out self, *, var _exceptions: _Exceptions, fill: Bool):
        self._data = ArcPointer(_exceptions^)
        self._fill = fill

    @staticmethod
    def from_dense(source: Mask, *, fill: Bool) raises -> Self:
        """Compress a mask in logical row-major order."""
        var indices = List[Int]()
        for i in range(len(source)):
            if source[i] != fill:
                _ = _checked_count(_checked_sum(len(indices), 1), size_of[Int]())
                indices.append(i)
        return Self(_exceptions=_Exceptions(source.shape(), len(source), indices^), fill=fill)

    def shape(self) -> List[Int]:
        return self._data[].shape.copy()

    def ndim(self) -> Int:
        return len(self._data[].shape)

    def __len__(self) -> Int:
        return self._data[].size

    def size(self) -> Int:
        return len(self)

    def stored_count(self) -> Int:
        return len(self._data[].indices)

    def fill_value(self) -> Optional[Bool]:
        """No fill is used when every position is explicit."""
        if self.stored_count() == len(self):
            return None
        return self._fill

    def indices(self) -> List[Int]:
        return self._data[].indices.copy()

    def __getitem__(self, index: Int) raises -> Bool:
        var target = _index(index, len(self))
        var found = ImmSpan(self._data[].indices).binary_search_by(lambda (at: Int) {target} -> Int: at - target)
        return self._fill != Bool(found)

    def __getitem__(self, *indices: Int) raises -> Bool:
        var coordinates = List[Int](capacity=len(indices))
        for i in range(len(indices)):
            coordinates.append(indices[i])
        return self[_coordinates(self._data[].shape, coordinates)]

    def __getitem__(self, empty: Tuple[]) raises -> Bool:
        if self.ndim() != 0:
            raise Error("Empty coordinates require a rank-zero sparse mask.")
        return self[0]

    def count(self) -> Int:
        """The number of true positions, including implicit ones."""
        return len(self) - self.stored_count() if self._fill else self.stored_count()

    def any(self) -> Bool:
        return self.count() != 0

    def all(self) -> Bool:
        return self.count() == len(self)

    def __invert__(self) -> Self:
        """Share the exception positions when negating the mask."""
        var result = self
        result._fill = not self._fill
        return result

    def to_dense(self, *, max_elements: Optional[Int] = None) raises -> Mask:
        """Materialize a packed Mask only on explicit request."""
        if max_elements and len(self) > max_elements.value():
            raise Error("Sparse materialization exceeds max_elements.")
        var bits = List[Bool](capacity=_checked_count(len(self), size_of[Bool]()))
        var slot = 0
        for i in range(len(self)):
            var invert = slot < self.stored_count() and self._data[].indices[slot] == i
            bits.append(self._fill != invert)
            slot += Int(invert)
        return Mask(bits, shape=self.shape())
