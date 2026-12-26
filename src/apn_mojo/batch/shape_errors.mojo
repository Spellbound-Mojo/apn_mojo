"""Typed checks for runtime shapes before constructing or changing a batch."""

from ..common.errors import ShapeError
from ._layout import _broadcast_shapes, _check_reshape_size, _row_major


def shape_size(
    shape: List[Int], *, expected: Optional[Int] = None
) raises ShapeError -> Int:
    """Check a batch shape without allocating its elements.

    Args:
        shape: Proposed dimensions in axis order.
        expected: Required element count, for example `len(values)` before reshape.

    Returns:
        The product of the dimensions, one for rank zero and zero for an empty axis.

    Raises:
        ShapeError for a negative dimension, overflow or a mismatched count.

    Examples:
        ```mojo
        from apn_mojo import shape_size

        print(shape_size([2, 3], expected=6))  # => 6
        ```
    """
    var strides = List[Int]()
    var size = _row_major(ImmSpan(shape), MutSpan(strides))
    if case .some(count) = expected:
        _check_reshape_size(size, count)
    return size


def broadcast_shape(left: List[Int], right: List[Int]) raises ShapeError -> List[Int]:
    """Check two shapes using trailing-axis broadcasting.

    Args:
        left: Dimensions of the first input.
        right: Dimensions of the second input.

    Returns:
        The common shape, including any empty axes.

    Raises:
        ShapeError for invalid input or output dimensions, or incompatible axes.

    Examples:
        ```mojo
        from apn_mojo import broadcast_shape

        var out = broadcast_shape([2, 1], [3])
        print(out[0], out[1])  # => 2 3
        ```
    """
    _ = shape_size(left)
    _ = shape_size(right)
    var result = _broadcast_shapes(left, right)
    _ = shape_size(result)
    return result^
