"""Copy a dense APN batch into an independently owned Numax tensor."""

from apn_mojo import Batch, RoundingMode
from layout.coord import DynamicCoord
from layout.layout import row_major
from max.gpu.host import DeviceContext
from numax.core.tensor import Dynamic


def to_numax[T: ImplicitlyCopyable & Deinitable, //, dtype: DType, rank: Int](
    values: Batch[T],
    *,
    rounding: RoundingMode = RoundingMode.nearest_even,
    ctx: DeviceContext.Optional = DeviceContext.NoneValue,
) raises -> Dynamic[dtype, rank]:
    """Copy a dense batch to a Numax tensor in logical row-major order.

    Parameters:
        dtype: Native element type accepted by `Batch.to_native`.
        rank: Number of axes. Dimensions can vary between calls.

    Args:
        values: Integer, Rational, Float or Ball batch. A Ball contributes
            only its midpoint and requires a floating-point destination.
        rounding: How to round floating-point results.
        ctx: Numax device context. Omit it to allocate on the host.

    Returns:
        An independent tensor with the same shape, including empty axes.

    Raises:
        If the rank differs, an integer result would be inexact or out of
        range, or Numax cannot allocate or populate the tensor.
    """
    if values.ndim() != rank:
        raise Error("to_numax expected rank ", rank, ", got ", values.ndim())
    var shape = values.shape()
    comptime Shape = DynamicCoord[DType.int64, rank]
    var extents = Shape()
    comptime for i in range(rank):
        # Each entry in this homogeneous coordinate has the same Int64 type.
        extents[i] = rebind[Shape.Ts[i]](Int64(shape[i]))
    return Dynamic[dtype, rank](
        row_major(extents), values.to_native[dtype](rounding=rounding), ctx
    )
