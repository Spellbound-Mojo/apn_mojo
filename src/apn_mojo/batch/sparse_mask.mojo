"""Boolean sparse output. Every stored position is the opposite of the fill."""

from std.memory import ArcPointer
from std.builtin.builtin_slice import StridedSlice, ContiguousSlice
from ._sparse_layout import _Exceptions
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


struct SparseMask(ImplicitlyCopyable, Sized):
    """A Boolean fill and the sorted flat positions that invert it.

    Examples:
        ```mojo
        from apn_mojo import SparseMask

        var m = SparseMask(shape=[5], fill=False, indices=[1, 3])
        print(m.count(), m.any())  # => 2 True
        ```
    """

    var _data: ArcPointer[_Exceptions]
    var _fill: Bool

    def __init__(out self, *, shape: List[Int], fill: Bool, indices: List[Int] = List[Int]()) raises:
        """Create a mask with a common Boolean fill.

        Args:
            shape: Dimensions in logical axis order.
            fill: The value at every position missing from `indices`.
            indices: Strictly increasing flat positions where the value is inverted.

        Raises:
            If the shape, allocation size or positions are invalid.
        """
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

    def _view(self, var layout: _Exceptions) -> Self:
        return Self(_exceptions=layout^, fill=self._fill)

    @staticmethod
    def from_dense(source: Mask, *, fill: Bool) raises -> Self:
        """Compress a dense mask in row-major order.

        Args:
            source: The dense mask to read.
            fill: The value to leave implicit.

        Returns:
            A sparse mask of the same shape and values.

        Raises:
            If the exceptions exceed the addressable storage size.
        """
        var indices = List[Int]()
        for i in range(len(source)):
            if source[i] != fill:
                _ = _checked_count(_checked_sum(len(indices), 1), size_of[Int]())
                indices.append(i)
        return Self(_exceptions=_Exceptions(source.shape(), len(source), indices^), fill=fill)

    def shape(self) -> List[Int]:
        """Read the mask dimensions.

        Returns:
            A copy of the dimensions in logical axis order.
        """
        return self._data[].shape.copy()

    def ndim(self) -> Int:
        """Read the rank.

        Returns:
            The number of axes, including axes of length zero.
        """
        return len(self._data[].shape)

    def __len__(self) -> Int:
        return self._data[].size

    def size(self) -> Int:
        """Count all logical positions.

        Returns:
            The product of the dimensions, or one for a scalar.
        """
        return len(self)

    def stored_count(self) -> Int:
        """Count the stored exceptions.

        Returns:
            The number of positions whose value differs from the fill.
        """
        return len(self._data[].indices())

    def fill_value(self) -> Optional[Bool]:
        """Read the implicit Boolean value.

        Returns:
            The fill, or None for an empty or fully explicit mask.
        """
        if self.stored_count() == len(self):
            return None
        return self._fill

    def indices(self) -> List[Int]:
        """Read the exception positions.

        Returns:
            A copy of the sorted flat indices in row-major order.
        """
        return self._data[].indices().copy()

    def reshape(self, shape: List[Int]) raises -> Self:
        """Change dimensions without changing size or copying positions.

        Args:
            shape: Nonnegative dimensions with the original element count.

        Returns:
            A sparse mask sharing the positions and any lookup index.

        Raises:
            If a dimension is negative, the size overflows or the element count changes.
        """
        return self._view(self._data[].reshaped(shape))

    def transpose(self, axes: List[Int]) raises -> Self:
        """Permute the axes in logical order.

        Args:
            axes: Source axis for each result axis. Negative axes count from the end.

        Returns:
            A sparse mask with the permuted shape and row-major positions.

        Raises:
            If the axes do not form a permutation or the position lists are too large.
        """
        return self._view(self._data[].transposed[False](axes))

    def transpose(self) raises -> Self:
        """Reverse the order of the axes.

        Returns:
            A sparse mask with reversed dimensions and row-major positions.

        Raises:
            If the position lists exceed addressable storage.
        """
        return self._view(self._data[].reversed_axes[False]())

    def at(self, axis: Int, index: Int) raises -> Self:
        """Select one index along an axis and drop that axis.

        Args:
            axis: Dimension to remove. Negative axes count from the end.
            index: Selected position, counting from the end for a negative index.

        Returns:
            A sparse mask of rank one less, including rank zero for a vector.

        Raises:
            If the axis or index is out of bounds or the position lists are too large.
        """
        return self._view(self._data[].at[False](axis, index))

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
            A sparse mask with the selected positions along this axis.

        Raises:
            If the axis is invalid, the step is zero or the position lists are too large.
        """
        return self._view(self._data[].sliced[False](axis, StridedSlice(start, stop, step)))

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
        return self._view(self._data[].flat_slice[False](selection))

    def __getitem__(self, selection: ContiguousSlice) raises -> Self:
        return self[StridedSlice(selection.start, selection.end, 1)]

    def __getitem__(self, index: Int) raises -> Bool:
        var target = _index(index, len(self))
        var found = self._data[].find(target)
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
        """Count true elements without expanding the mask.

        Returns:
            The number of true positions, including implicit ones.
        """
        return len(self) - self.stored_count() if self._fill else self.stored_count()

    def any(self) -> Bool:
        """Test whether at least one element is true.

        Returns:
            True if the mask has a true element. Empty masks return False.
        """
        return self.count() != 0

    def all(self) -> Bool:
        """Test whether every element is true.

        Returns:
            True if no element is false, including for empty masks.
        """
        return self.count() == len(self)

    def __invert__(self) -> Self:
        """Share the exception positions when negating the mask."""
        var result = self
        result._fill = not self._fill
        return result

    def to_dense(self, *, max_elements: Optional[Int] = None) raises -> Mask:
        """Materialize a packed dense mask.

        Args:
            max_elements: Optional upper bound on the logical size, checked before allocation.

        Returns:
            A Mask with the same shape and values.

        Raises:
            If the logical size exceeds the bound or the allocation is too large.
        """
        if max_elements and len(self) > max_elements.value():
            raise Error("Sparse materialization exceeds max_elements.")
        var bits = List[Bool](capacity=_checked_count(len(self), size_of[Bool]()))
        var slot = 0
        for i in range(len(self)):
            var invert = slot < self.stored_count() and self._data[].indices()[slot] == i
            bits.append(self._fill != invert)
            slot += Int(invert)
        return Mask(bits, shape=self.shape())
