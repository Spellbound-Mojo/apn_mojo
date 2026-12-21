"""Numeric-family-independent ordered folds and fixed padded binary trees."""


from std.memory import ArcPointer
from ._lanes import _ReductionInputs
from ._sparse_lanes import _RunCursor, _Segment
from ._layout import _FlatLayout


@fieldwise_init
struct _DotInputs[T: ImplicitlyCopyable & Deinitable](_ReductionInputs):
    """Two retained storage operands, each with its own logical traversal."""

    var left: Self.T
    var right: Self.T
    var a: ArcPointer[_FlatLayout]
    var b: ArcPointer[_FlatLayout]

    def length(self) -> Int:
        return self.a[].size


trait _ReductionOperation(Movable):
    comptime Inputs: _ReductionInputs
    comptime Value: Movable & Deinitable
    comptime Result: Movable & Deinitable

    def validate(self, inputs: Self.Inputs) raises:
        ...

    def prepare(mut self, inputs: Self.Inputs, base: Int) raises:
        ...

    def identity(self) raises -> Self.Value:
        ...

    def element(mut self, inputs: Self.Inputs, base: Int, piece: _Segment) raises -> Self.Value:
        ...

    def combine(
        mut self, left: Self.Value, right: Self.Value, start: Int, end: Int
    ) raises -> Self.Value:
        ...

    def scale_exact_run(self, left: Self.Value, mut right: Self.Value, count: Int) raises -> Int:
        """Scale right by a certified prefix length. Zero leaves right unchanged."""
        return 0

    def unchanged(self, previous: Self.Value, updated: Self.Value) -> Bool:
        """Opt into skipping the rest of a repeated input after a fixed point."""
        return False

    def singleton(mut self, value: Self.Value) raises -> Self.Value:
        ...

    def finish(mut self, var value: Self.Value) raises -> Self.Result:
        ...


def _reduction_tree[
    O: _ReductionOperation
](
    mut operation: O,
    inputs: O.Inputs,
    base: Int,
    start: Int128,
    width: Int128,
    mut cursor: _RunCursor[_, O.Inputs.compressed],
) raises -> O.Value:
    # Only nonempty subtrees of width >= 2 reach here. Read leaf pairs
    # directly and replace an entirely padded right subtree by the identity.
    var half = width // 2
    var middle = start + half
    var left: O.Value
    var right: O.Value
    if half == 1:
        left = operation.element(inputs, base, cursor.at(Int(start)))
    else:
        left = _reduction_tree(operation, inputs, base, start, half, cursor)
    comptime if O.Inputs.compressed:
        # Only a complete, uniform subtree has identical halves. The first
        # half already raised any trap and recorded all sticky flags. Keep
        # the parent addition, with its original range and rounding.
        # After the left half, the cursor points at its final run.
        if Int128(cursor.current.start) <= start and start + width <= Int128(cursor.current.end):
            return operation.combine(left, left, Int(start), Int(start + width))
    if middle >= Int128(inputs.length()):
        right = operation.identity()
    elif half == 1:
        right = operation.element(inputs, base, cursor.at(Int(middle)))
    else:
        right = _reduction_tree(operation, inputs, base, middle, half, cursor)
    return operation.combine(
        left,
        right,
        Int(start),
        Int(min(start + width, Int128(inputs.length()))),
    )


def _execute_reduction[
    tree: Bool, O: _ReductionOperation
](mut operation: O, inputs: O.Inputs, base: Int = 0) raises -> O.Result:
    operation.validate(inputs)
    var length = inputs.length()
    if length < 0:
        raise Error(
            "Cannot reduce a negative sequence length; supply a valid input"
            " descriptor. The destination is unchanged."
        )
    operation.prepare(inputs, base)
    if not length:
        return operation.finish(operation.identity())
    var cursor = inputs.pieces(base, 0, length)
    comptime if tree:
        if length == 1:
            var value = operation.element(inputs, base, cursor.at(0))
            return operation.finish(operation.singleton(value))
        # Native sequence lengths fit Int; their padded width fits Int128.
        var width = Int128(1)
        while width < Int128(length):
            width *= 2
        var result = _reduction_tree(operation, inputs, base, 0, width, cursor)
        return operation.finish(result^)
    else:
        var result = operation.identity()
        var index = 0
        while index < length:
            var piece = cursor.at(index)
            var value = operation.element(inputs, base, piece)
            var end = piece.end
            comptime if O.Inputs.compressed:
                if end - index > 1:
                    var exact = operation.scale_exact_run(result, value, end - index)
                    if exact:
                        result = operation.combine(result, value, index, index + exact)
                        index += exact
                        continue
            while index < end:
                var updated = operation.combine(result, value, index, index + 1)
                index += 1
                comptime if O.Inputs.compressed:
                    if index < end and operation.unchanged(result, updated):
                        index = end
                result = updated^
        return operation.finish(result^)
