"""Float arithmetic/status adapter; traversal belongs to batch._reduce_exec."""

from ..batch._lanes import _Lanes
from ..batch._sparse_lanes import _Segment
from ..batch._reduce_exec import _DotInputs, _ReductionOperation
from ..integer.value import Integer
from ..integer._word_math import _trailing_zero_bits
from ._batch_ops import _FloatOperand
from ._reductions import _dot_metadata
from ._format import _merge_float_formats
from ._arithmetic import _FloatArgument, _float_argument, _float_operation
from ._input import _FloatInput
from ._rounding import _RoundedBinary, _finish_round
from .context import ArithmeticContext, FloatFormat
from .status import NumericStatus
from .value import Float


def _metadata_argument(input: _FloatOperand, index: Int) -> _FloatArgument:
    var metadata = _dot_metadata(input, index)
    return _FloatArgument(
        _FloatInput(
            metadata.kind,
            metadata.negative,
            Integer(1 if metadata.kind == 1 else 0),
            Integer(1),
            0,
        ),
        metadata.format,
        0,
    )


struct _FloatOrderedReduction[dot: Bool, sparse: Bool = False](_ReductionOperation):
    comptime Inputs = _DotInputs[_FloatOperand] if Self.dot else _Lanes[Float, Self.sparse]
    comptime Value = _FloatArgument
    comptime Result = _RoundedBinary
    var context: Optional[ArithmeticContext]
    var target: ArithmeticContext
    var name: String
    var flags: Int
    var direction: Int
    var steps: Int128
    var fail_after_step: Int
    var fail: Bool

    def __init__(
        out self,
        name: String,
        context: Optional[ArithmeticContext],
        fail_after_step: Int = -1,
        fail: Bool = False,
    ) raises:
        self.context = context
        self.target = ArithmeticContext()
        self.name = name
        self.flags = 0
        self.direction = 0
        self.steps = 0
        self.fail_after_step = fail_after_step
        self.fail = fail

    def validate(self, inputs: Self.Inputs) raises:
        comptime if Self.dot:
            if inputs.length() != inputs.b[].size:
                raise Error(
                    String(
                        "Cannot compute ",
                        self.name,
                        " for lengths ",
                        inputs.length(),
                        " and ",
                        inputs.b[].size,
                        (
                            "; use equal-length batches. No"
                            " broadcasting is performed. The destination is"
                            " unchanged."
                        ),
                    )
                )

    def prepare(mut self, inputs: Self.Inputs, base: Int) raises:
        comptime if Self.dot:
            self.prepare_dot(inputs)
        else:
            self.prepare_sum[Float.format](inputs, base)

    def prepare_sum[
        T: ImplicitlyCopyable & Deinitable, compressed: Bool, //, get_format: def(T) thin -> FloatFormat,
    ](
        mut self, lanes: _Lanes[T, compressed], base: Int,
    ) raises:
        # The initial target carries the source format for an empty lane.
        if self.context:
            self.target = self.context.value()
            return
        var format: Optional[FloatFormat] = None
        for piece in lanes.pieces(base, 0, lanes.length()):
            var index = piece.start
            var current = get_format(lanes.piece(base, piece))
            try:
                format = _merge_float_formats(format, current)
            except error:
                raise Error(String(self.name, " element ", index, ": ", error))
        if format:
            self.target = ArithmeticContext(_format_of=format.value())

    def prepare_dot(mut self, inputs: _DotInputs[_FloatOperand]) raises:
        var format: Optional[FloatFormat] = None
        for index in range(inputs.length()):
            var left = _dot_metadata(inputs.left, inputs.a[].position(index)).format
            var right = _dot_metadata(inputs.right, inputs.b[].position(index)).format
            try:
                var current = _merge_float_formats(
                    left, right, context=self.context
                )
                format = _merge_float_formats(
                    format, current, context=self.context
                )
            except error:
                raise Error(String(self.name, " element ", index, ": ", error))
        if not format:
            format = _merge_float_formats(
                inputs.left.format(), inputs.right.format(), context=self.context
            )
        self.target = (
            self.context.value() if self.context else ArithmeticContext(
                _format_of=format.value()
            )
        )

    def identity(self) raises -> Self.Value:
        return _float_argument(Float.zero(context=self.target))

    def record(
        mut self,
        result: _RoundedBinary,
        stage: StaticString,
        start: Int,
        end: Int,
    ) raises -> Self.Value:
        if self.steps == Int128(self.fail_after_step):
            raise Error(
                String(
                    "Injected ",
                    self.name,
                    " ",
                    stage,
                    " failure at logical range [",
                    start,
                    ", ",
                    end,
                    (
                        "); retry the operation. The destination is"
                        " unchanged."
                    ),
                )
            )
        self.steps += 1
        self.flags |= result.status._flags
        self.direction = result.status._direction
        return _float_argument(Float(_rounded=result))

    def element(mut self, inputs: Self.Inputs, base: Int, piece: _Segment) raises -> Self.Value:
        comptime if not Self.dot:
            return _float_argument(inputs.piece(base, piece))
        else:
            var index = piece.start
            var i = inputs.a[].position(index)
            var j = inputs.b[].position(index)
            var a = _metadata_argument(inputs.left, i)
            var b = _metadata_argument(inputs.right, j)
            if a.value.kind == 1 and b.value.kind == 1:
                a = inputs.left.value(i)
                b = inputs.right.value(j)
            var result: _RoundedBinary
            try:
                result = _float_operation(a, b, 2, self.target)
            except error:
                raise Error(
                    String(
                        self.name, " product at element ", index, ": ", error
                    )
                )
            return self.record(result, "product", index, index + 1)

    def combine(
        mut self, left: Self.Value, right: Self.Value, start: Int, end: Int
    ) raises -> Self.Value:
        var result: _RoundedBinary
        try:
            result = _float_operation(left, right, 0, self.target)
        except error:
            raise Error(
                String(
                    self.name,
                    " addition at logical range [",
                    start,
                    ", ",
                    end,
                    "): ",
                    error,
                )
            )
        return self.record(result, "addition", start, end)

    def scale_exact_run(self, left: Self.Value, mut right: Self.Value, count: Int) raises -> Int:
        """Prove every nonzero prefix lies on a representable binary grid.

        The accumulator and fill are dyadic. Each prefix is a multiple of
        2**low, with magnitude strictly below 2**high by the triangle
        inequality. An exact zero from cancellation has the usual rounding
        sign. A zero fill needs only one addition to settle its sign.
        """
        ref a = left.value
        ref b = right.value
        if a.kind > 1 or b.kind > 1:
            return 0
        if b.kind == 0:
            return count
        var low = b.scale + Int128(_trailing_zero_bits(b.numerator))
        var high = b.scale + Int128(b.numerator.magnitude_bit_length())
        var fmt = self.target.format()
        # From zero, multiples of ±2**low through the 2**p-th are
        # representable: all earlier coefficients fit in p bits and the
        # endpoint is a power of two. Resume at the first possible rounding.
        if a.kind == 0 and high == low + 1 and not fmt._is_exact():
            var p = fmt.precision()
            if p > 0 and p < 63 and high >= Int128(fmt.emin()) and high + Int128(p) <= Int128(fmt.emax()):
                var limit = 1 << p
                if count >= limit:
                    right.value.numerator = b.numerator * limit
                    return limit
        high += Int128(Integer(count - 1).magnitude_bit_length())
        if a.kind == 1:
            low = min(low, a.scale + Int128(_trailing_zero_bits(a.numerator)))
            high = 1 + max(high, a.scale + Int128(a.numerator.magnitude_bit_length()))
        if low + 1 < Int128(fmt.emin()) or high > Int128(fmt.emax()) or high - low > Int128(fmt.precision()):
            return 0
        right.value.numerator = b.numerator * count
        return count

    def unchanged(self, previous: Self.Value, updated: Self.Value) -> Bool:
        # Both accumulators were rounded to the same target. Their exact
        # decoded inputs include the sign of zero. Repeating a successful
        # identical addition gives the same flags, direction and result.
        ref a = previous.value
        ref b = updated.value
        return (
            a.kind == b.kind and a.negative == b.negative and a.scale == b.scale
            and a.numerator == b.numerator and a.denominator == b.denominator
        )

    def singleton(mut self, value: Self.Value) raises -> Self.Value:
        var result: _RoundedBinary
        try:
            result = Float._rounded_input(value.value, self.target)
        except error:
            raise Error(String(self.name, " singleton at element 0: ", error))
        return self.record(result, "singleton", 0, 1)

    def finish(mut self, var value: Self.Value) raises -> Self.Result:
        # Identity, combine and singleton already produce the target format.
        var source = value.value
        var result = _RoundedBinary(
            source.kind,
            source.negative,
            source.numerator,
            Int(
                source.scale + Int128(self.target.format().precision())
            ) if source.kind
            == 1 else 0,
            self.target.format(),
            NumericStatus._make(self.flags, self.direction),
        )
        return _finish_round(result, self.target, self.fail)
