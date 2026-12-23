"""A maximum shift and a certified log1p correction for each real lane."""

from ..integer.value import Integer
from ..rational.value import Rational
from ..float.value import Float
from ..float.context import ArithmeticContext, FloatFormat
from ..float._arithmetic import _FloatArgument, _float_special
from ..float._elementary import _exact_float
from ..float._information import _log_sum_correction
from ..float._reductions import _SumFlags
from ..float._rounding import _inexact_error
from ..ball.value import Ball, _BallArgument
from ..ball._arithmetic import _ball_add_assign
from ..ball._certified import _Enclosure, _bit_length, _round_certified
from ..ball._information import _exp_tail, _log_increment, _operand
from ..ball._special import _add, _sub, _mul_n
from ._lanes import _LaneKernel, _Lanes, _reduce_lanes
from ._exact_reduce import _before
from ._float_folds import _observe
from ._array import _default_format
from .reductions import _formats
from .value import _UnaryBatch
from .sparse import _Sparse, _Stored


@fieldwise_init
struct _LogSumEnclosure[
    E: ImplicitlyCopyable & Deinitable, sparse: Bool, origin: ImmOrigin,
](_Enclosure):
    # The synchronous retry loop borrows the lane plan and retained inputs.
    var lanes: Pointer[_Lanes[Self.E, Self.sparse], Self.origin]
    var base: Int
    var maximum: Self.E
    var implicit_count: Int

    def describe(self) raises -> String:
        return String("logsumexp on a lane of length ", self.lanes[].length())

    def enclosure(self, precision: Int) raises -> Ball:
        ref lanes = self.lanes[]
        var w = precision + 16
        var shift = _operand(_BallArgument(_number=_FloatArgument(self.maximum)), w)
        var tail = Ball(0, precision=w)
        var ties = 0
        var fill_count = self.implicit_count
        for piece in lanes.pieces(self.base, 0, lanes.length()):
            var n = 1
            comptime if Self.sparse:
                if not piece.slot:
                    if not fill_count:
                        continue
                    n = fill_count
                    fill_count = 0
            ref x = lanes.piece(self.base, piece)
            comptime if Self.E == Float:
                if rebind[Float](x).is_infinite():
                    continue
            if not _before[Self.E, True](self.maximum, x):
                ties += n
                continue
            var gap: Ball
            comptime if Self.E == Rational:
                # Subtract before enclosing so two large nearby fractions
                # need only the precision of their difference.
                var d = rebind[Rational](self.maximum) - rebind[Rational](x)
                gap = _operand(_BallArgument(d), w)
            else:
                gap = _sub(shift, Ball(_FloatArgument(x)), w)
            var term = _exp_tail(gap, w)
            if n != 1:
                term = _mul_n(term, Integer(n), w)
            _ball_add_assign(tail, term, w)
        # Leave one maximum outside the sum. Its exp(0) is the 1 in
        # log1p, so adding tiny terms never loses them to a rounded 1.
        if ties > 1:
            _ball_add_assign(tail, Ball(Integer(ties - 1)), w)
        return _add(shift, _log_increment(tail, w), w)


@fieldwise_init
struct _LogSumExp[E: ImplicitlyCopyable & Deinitable, sparse: Bool](_LaneKernel):
    comptime Element = Self.E
    comptime Result = Float
    comptime compressed = Self.sparse
    var context: Optional[ArithmeticContext]
    var default: FloatFormat

    def reduce_lane(self, lanes: _Lanes[Self.E, Self.sparse], j: Int) raises -> Float:
        if not lanes.length():
            var empty = self.context.value() if self.context else ArithmeticContext(_format_of=self.default)
            return Float(_rounded=_float_special(2, True, 0, empty, False))
        var base = lanes.base(j)
        var first = lanes.at(base, 0)
        var second = first
        var count = 0
        var implicit_count = 0
        var flags = _SumFlags()
        for piece in lanes.pieces(base, 0, lanes.length()):
            ref x = lanes.piece(base, piece)
            var n = piece.end - piece.start
            comptime if Self.sparse:
                if not piece.slot:
                    implicit_count += n
            comptime if Self.E == Float:
                ref value = rebind[Float](x)
                _observe(value, piece.start, self.context, flags, "logsumexp")
                if not value.is_finite():
                    continue
            # Track the runner-up with multiplicity. Two copies of the
            # maximum leave no gap, even when both come from one fill run.
            if not count or _before[Self.E, True](x, first):
                second = x if n > 1 else first
                first = x
            elif count == 1 or _before[Self.E, True](x, second):
                second = x
            count += n
        var target = self.context.value() if self.context else ArithmeticContext(_format_of=flags.format.value())
        if flags.nan:
            return Float(_rounded=_float_special(3, False, 0, target, False))
        if flags.positive_infinity or not count:
            return Float(_rounded=_float_special(2, not flags.positive_infinity, 0, target, False))
        var high = _FloatArgument(first)
        if count == 1:
            return Float(_rounded=Float._rounded_input(high.value, target))
        if target.format()._is_exact():
            raise _inexact_error("logsumexp")
        var point = _exact_float(high)
        if point:
            var close = _log_sum_correction(
                point.value(), _FloatArgument(second), target, _bit_length(count - 2),
            )
            if close:
                return Float(_rounded=close.take())
        var kernel = _LogSumEnclosure[Self.E, Self.sparse, origin_of(lanes)](
            Pointer(to=lanes), base, first^, implicit_count,
        )
        return Float(_rounded=_round_certified(kernel, target))


def _logsumexp_lanes[V: _UnaryBatch](
    values: V, axes: List[Int], every: Bool, keepdims: Bool, context: Optional[ArithmeticContext],
) raises -> _Stored[V, Float]:
    comptime E = V.Element
    comptime assert E == Float or E == Integer or E == Rational, (
        "logsumexp requires a batch of Integer, Rational or Float values."
    )
    var default = _default_format()
    comptime if E == Float:
        default = _formats(values)[0]
    else:
        if not context:
            raise Error("Integer and Rational logsumexp require an explicit ArithmeticContext. Pass context=ArithmeticContext().")
    var kernel = _LogSumExp[E, _Sparse[V]](context, default)
    return rebind_var[_Stored[V, Float]](_reduce_lanes(kernel, values, axes, every, keepdims, False))
