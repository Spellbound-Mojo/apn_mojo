"""Paired arithmetic adapter for the family-independent ordered executor."""

from ..batch._lanes import _Lanes
from ..batch._sparse_lanes import _Segment
from ..batch._reduce_exec import _DotInputs, _ReductionOperation
from ..float._arithmetic import _FloatArgument
from ..float._batch_ops import _FloatOperand
from ..float._rounding import _RoundedBinary
from ..float._ordered_reductions import _FloatOrderedReduction
from ..float.context import ArithmeticContext
from ..float.value import Float
from ..float._reductions import _dot_shape
from ._arithmetic import _complex_operation
from ._batch_ops import _ComplexOperand
from ._format import _ComplexFormats
from ._input import _ComplexArgument
from ._reductions import _dot_component
from .context import ComplexContext, _ComplexContextArgument
from .status import ComplexStatus
from .value import Complex


struct _ComplexOrderedReduction[dot: Bool, sparse: Bool = False](_ReductionOperation):
    comptime Inputs = _DotInputs[_ComplexOperand] if Self.dot else _Lanes[Complex, Self.sparse]
    comptime Value = _ComplexArgument
    comptime Result = Tuple[Complex, ComplexStatus]
    var real: _FloatOrderedReduction[Self.dot]
    var imag: _FloatOrderedReduction[Self.dot]
    var name: String

    def __init__(
        out self,
        name: String,
        context: _ComplexContextArgument = _ComplexContextArgument(),
        *,
        fail_after_step: Int = -1,
        fail_component: Int = 0,
        fail: Bool = False,
    ) raises:
        self.name = String("Complex ", name)
        var real_context: Optional[ArithmeticContext] = None
        var imag_context: Optional[ArithmeticContext] = None
        if context:
            real_context = context.value().real()
            imag_context = context.value().imag()
        self.real = _FloatOrderedReduction[Self.dot](
            String(self.name, " real component"),
            real_context,
            fail_after_step if fail_component == 0 else -1,
            fail and fail_component == 0,
        )
        self.imag = _FloatOrderedReduction[Self.dot](
            String(self.name, " imaginary component"),
            imag_context,
            fail_after_step if fail_component == 1 else -1,
            fail and fail_component == 1,
        )

    def validate(self, inputs: Self.Inputs) raises:
        comptime if Self.dot:
            _dot_shape(inputs.length(), inputs.b[].size, self.name)

    def prepare(mut self, inputs: Self.Inputs, base: Int) raises:
        # Both component metadata scans finish before any arithmetic can trap.
        comptime if Self.dot:
            self.real.prepare_dot(_DotInputs[_FloatOperand](
                _dot_component(inputs.left, False), _dot_component(inputs.right, False), inputs.a, inputs.b,
            ))
            self.imag.prepare_dot(_DotInputs[_FloatOperand](
                _dot_component(inputs.left, True), _dot_component(inputs.right, True), inputs.a, inputs.b,
            ))
        else:
            self.real.prepare_sum[Complex.real_format](inputs, base)
            self.imag.prepare_sum[Complex.imag_format](inputs, base)
        _ = _ComplexFormats(
            self.real.target.format(), self.imag.target.format()
        )

    def identity(self) raises -> Self.Value:
        return _ComplexArgument(real=self.real.identity(), imag=self.imag.identity())

    def element(mut self, inputs: Self.Inputs, base: Int, piece: _Segment) raises -> Self.Value:
        comptime if not Self.dot:
            return _ComplexArgument(inputs.piece(base, piece))
        else:
            var index = piece.start
            var target = ComplexContext(
                real=self.real.target, imag=self.imag.target
            )
            var result: Tuple[_RoundedBinary, _RoundedBinary]
            try:
                result = _complex_operation(
                    inputs.left.value(inputs.a[].position(index)),
                    inputs.right.value(inputs.b[].position(index)),
                    2,
                    _ComplexContextArgument(target),
                )
            except error:
                raise Error(
                    String(
                        self.name, " product at element ", index, ": ", error
                    )
                )
            var real = self.real.record(result[0], "product", index, index + 1)
            var imag = self.imag.record(result[1], "product", index, index + 1)
            return _ComplexArgument(real=real, imag=imag)

    def combine(
        mut self, left: Self.Value, right: Self.Value, start: Int, end: Int
    ) raises -> Self.Value:
        var real = self.real.combine(left.real, right.real, start, end)
        var imag = self.imag.combine(left.imag, right.imag, start, end)
        return _ComplexArgument(real=real, imag=imag)

    def scale_exact_run(self, left: Self.Value, mut right: Self.Value, count: Int) raises -> Int:
        # Both components must pass before changing either input.
        var scaled = right
        if self.real.scale_exact_run(left.real, scaled.real, count) != count:
            return 0
        if self.imag.scale_exact_run(left.imag, scaled.imag, count) != count:
            return 0
        right = scaled^
        return count

    def unchanged(self, previous: Self.Value, updated: Self.Value) -> Bool:
        return self.real.unchanged(previous.real, updated.real) and self.imag.unchanged(previous.imag, updated.imag)

    def singleton(mut self, value: Self.Value) raises -> Self.Value:
        var real = self.real.singleton(value.real)
        var imag = self.imag.singleton(value.imag)
        return _ComplexArgument(real=real, imag=imag)

    def finish(mut self, var value: Self.Value) raises -> Self.Result:
        var real = self.real.finish(value.real)
        var imag = self.imag.finish(value.imag)
        return (
            Complex(_real=Float(_rounded=real), _imag=Float(_rounded=imag)),
            ComplexStatus._make(real.status, imag.status),
        )
