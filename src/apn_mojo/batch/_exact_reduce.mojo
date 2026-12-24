"""Exact lane kernels and adapters for explicitly ordered reductions."""

from ._reduce_exec import _DotInputs, _ReductionOperation
from ._sparse_lanes import _Segment
from ..integer.value import Integer
from ..rational.value import Rational
from ..rational._batch_storage import _RationalInput
from ._lanes import _Fold, _LanePlan, _Lanes, _reduce_lanes
from .value import Batch, _UnaryBatch
from .sparse import _Sparse
from ..float.value import Float
from ..ball.value import Ball
from ..ball.math import maximum as _ball_maximum, minimum as _ball_minimum


@always_inline
def _reduction_checkpoint[T: ImplicitlyCopyable & Deinitable, checked: Bool](
    position: Int, fail: Int, count: Int = 1,
) raises:
    # The unchecked specialization has no branch in the arithmetic loop.
    comptime if checked:
        if position <= fail and fail < position + count:
            raise Error(String(
                "Injected ", "integer" if T == Integer else "Rational",
                " reduction failure after logical element ", fail,
                "; the destination is unchanged. Retry the operation.",
            ))


struct _ExactReduction[rational: Bool, dot: Bool](_ReductionOperation):
    comptime Value: ImplicitlyCopyable & Deinitable = Rational if Self.rational else Integer
    comptime Inputs = _DotInputs[_RationalInput] if Self.dot else _Lanes[Self.Value]
    comptime Result = Self.Value
    var fail_after_step: Int
    var steps: Int128

    def __init__(out self, fail_after_step: Int = -1):
        self.fail_after_step = fail_after_step
        self.steps = 0

    def validate(self, inputs: Self.Inputs) raises:
        comptime if Self.dot:
            if inputs.length() != inputs.b[].size:
                raise Error(
                    String(
                        "Cannot compute dot_sequential for lengths ",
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
        pass

    def identity(self) raises -> Self.Value:
        comptime if Self.rational:
            return rebind[Self.Value](Rational(0))
        else:
            return rebind[Self.Value](Integer(0))

    def element(mut self, inputs: Self.Inputs, base: Int, piece: _Segment) raises -> Self.Value:
        var index = piece.start
        comptime if not Self.dot:
            return inputs.at(base, index)
        else:
            var a = inputs.a[].position(index)
            var b = inputs.b[].position(index)
            if inputs.left.is_zero(a) or inputs.right.is_zero(b):
                return self.identity()
            comptime if Self.rational:
                return rebind[Self.Value](inputs.left.value(a) * inputs.right.value(b))
            else:
                return rebind[Self.Value](inputs.left.component(False, a) * inputs.right.component(False, b))

    def combine(
        mut self, left: Self.Value, right: Self.Value, start: Int, end: Int
    ) raises -> Self.Value:
        if self.steps == Int128(self.fail_after_step):
            raise Error(
                "Injected exact reduction failure; retry the operation. The"
                " destination is unchanged."
            )
        self.steps += 1
        comptime if Self.rational:
            return rebind[Self.Value](
                rebind[Rational](left) + rebind[Rational](right)
            )
        else:
            return rebind[Self.Value](
                rebind[Integer](left) + rebind[Integer](right)
            )

    def singleton(mut self, value: Self.Value) raises -> Self.Value:
        return value

    def finish(mut self, var value: Self.Value) raises -> Self.Result:
        return value^


# ----------------------------------------------- kernels for the lane driver
# The built-in exact reductions are kernels of the same driver as lift: each
# folds runs of a lane and combines partial results in order. Exact results
# do not depend on grouping, so every kernel may be split into chunks.


def _empty_extreme[T: ImplicitlyCopyable & Deinitable](maximum: Bool, index: Bool = False) -> Error:
    return Error(String(
        "Cannot compute ", "arg" if index else "", "max" if maximum else "min", " of an empty ",
        "integer" if T == Integer else "Rational" if T == Rational else "Float" if T == Float else "Ball",
        " selection; check len(values) and choose a fallback, or supply at least one value.",
        "" if T == Integer else " The destination is unchanged.",
    ))


struct _IntegerTotal[products: Bool](Movable):
    """An exact sum or sum of products for one chunk.

    Keep the two uses separate so the plain sum can omit overflow checks.
    A chunk has fewer than 2**63 terms, each native addend below 2**64
    in magnitude. Products of two Int64 values can reach 2**126.
    """

    var small: Int128
    var large: Integer

    def __init__(out self):
        self.small = 0
        self.large = Integer()

    @always_inline
    def add(mut self, value: Integer) raises where not Self.products:
        if value._storage.isa[Int64]():
            self.small += Int128(value._storage[Int64])
        elif value._storage.isa[UInt64]():
            self.small += Int128(value._storage[UInt64])
        elif value._word_count() <= 2:
            var magnitude = Int128(value._low_magnitude())
            self.small += -magnitude if value._negative() else magnitude
        else:
            self.large += value

    @always_inline
    def add_product(mut self, a: Integer, b: Integer) raises where Self.products:
        if a._storage.isa[Int64]() and b._storage.isa[Int64]():
            # Stay in [-Int128.max, Int128.max] so conversion can
            # negate a negative partial without overflowing.
            var term = Int128(a._storage[Int64]) * Int128(b._storage[Int64])
            if (term > 0 and self.small > Int128.max - term) or (
                term < 0 and self.small < -Int128.max - term
            ):
                self.large += Integer._from_int128(self.small)
                self.small = 0
            self.small += term
        else:
            self.large._addmul(a, b)

    def finish(deinit self) raises -> Integer:
        if not self.small:
            return self.large^
        if not self.large:
            return Integer._from_int128(self.small)
        return self.large + Integer._from_int128(self.small)


def _integer_moments[total: Bool, squares: Bool, checked: Bool, sparse: Bool](
    lanes: _Lanes[Integer, sparse], j: Int, start: Int, end: Int, fail: Int = -1,
) raises -> Tuple[Integer, Integer]:
    """Collect only the requested moments, visiting each stored value once."""
    var base = lanes.base(j)
    var values = _IntegerTotal[False]()
    var products = _IntegerTotal[True]()
    var missing = 0
    for k in lanes.pieces(base, start, end):
        comptime if sparse:
            if not k.slot:
                var n = k.end - k.start
                missing += n
                _reduction_checkpoint[Integer, checked](k.start, fail, n)
                continue
        ref value = lanes.piece(base, k)
        comptime if total:
            values.add(value)
        comptime if squares:
            products.add_product(value, value)
        _reduction_checkpoint[Integer, checked](k.start, fail)
    # All gaps in a sparse chunk share their fill and multiplicity.
    comptime if sparse:
        if missing and lanes.values[].fill.__bool__():
            ref fill = lanes.values[].fill
            var term = fill * missing
            comptime if total:
                values.add(term)
            comptime if squares:
                products.add_product(term, fill)
    return (values^.finish(), products^.finish())


@fieldwise_init
struct _IntegerSumFold[checked: Bool, sparse: Bool = False](_Fold):
    comptime compressed = Self.sparse
    comptime Element = Integer
    comptime Partial = Integer
    comptime Result = Integer
    var fail: Int

    def fold(self, lanes: _Lanes[Integer, Self.compressed], j: Int, start: Int, end: Int, opening: Bool) raises -> Integer:
        return _integer_moments[True, False, Self.checked, Self.sparse](lanes, j, start, end, self.fail)[0]

    def combine(self, left: Integer, right: Integer, lanes: _Lanes[Integer, Self.compressed], j: Int, k: Int) raises -> Integer:
        return left + right

    def finish(self, var partial: Integer) raises -> Integer:
        return partial^


@fieldwise_init
struct _RationalSumFold[checked: Bool, sparse: Bool = False](_Fold):
    comptime compressed = Self.sparse
    comptime Element = Rational
    comptime Partial = Rational
    comptime Result = Rational
    var fail: Int

    def fold(self, lanes: _Lanes[Rational, Self.compressed], j: Int, start: Int, end: Int, opening: Bool) raises -> Rational:
        var base = lanes.base(j)
        var result = Rational()
        for k in lanes.pieces(base, start, end):
            ref value = lanes.piece(base, k)
            var n = k.end - k.start
            if value.__bool__():
                var term = value * Rational(n) if n > 1 else value
                result = result + term if result.__bool__() else term
            _reduction_checkpoint[Rational, Self.checked](k.start, self.fail, n)
        return result^

    def combine(self, left: Rational, right: Rational, lanes: _Lanes[Rational, Self.compressed], j: Int, k: Int) raises -> Rational:
        return left + right

    def finish(self, var partial: Rational) raises -> Rational:
        return partial^


@fieldwise_init
struct _ProductFold[T: ImplicitlyCopyable & Deinitable, checked: Bool, sparse: Bool = False](_Fold):
    """Exact products; a zero in a run ends it without further growth."""

    comptime compressed = Self.sparse
    comptime Element = Self.T
    comptime Partial = Self.T
    comptime Result = Self.T
    var fail: Int

    def fold(self, lanes: _Lanes[Self.T, Self.compressed], j: Int, start: Int, end: Int, opening: Bool) raises -> Self.T:
        comptime assert Self.T == Integer or Self.T == Rational
        var base = lanes.base(j)
        for k in lanes.pieces(base, start, end):
            comptime if Self.T == Integer:
                if not rebind[Integer](lanes.piece(base, k)).__bool__():
                    return rebind[Self.T](Integer())
            else:
                if not rebind[Rational](lanes.piece(base, k)).__bool__():
                    comptime if Self.checked:
                        _reduction_checkpoint[Rational, True](start, self.fail, end - start)
                    return rebind[Self.T](Rational())
        var result: Self.T
        comptime if Self.T == Integer:
            result = rebind[Self.T](Integer(1))
        else:
            result = rebind[Self.T](Rational(1))
        for k in lanes.pieces(base, start, end):
            var n = k.end - k.start
            comptime if Self.T == Integer:
                ref value = rebind[Integer](lanes.piece(base, k))
                var factor = value ** Integer(n) if n > 1 else value
                result = rebind[Self.T](rebind[Integer](result) * factor)
            else:
                ref value = rebind[Rational](lanes.piece(base, k))
                var factor = value ** Integer(n) if n > 1 else value
                result = rebind[Self.T](rebind[Rational](result) * factor)
            _reduction_checkpoint[Self.T, Self.checked](k.start, self.fail, n)
        return result^

    def combine(self, left: Self.T, right: Self.T, lanes: _Lanes[Self.T, Self.compressed], j: Int, k: Int) raises -> Self.T:
        comptime if Self.T == Integer:
            return rebind[Self.T](rebind[Integer](left) * rebind[Integer](right))
        else:
            return rebind[Self.T](rebind[Rational](left) * rebind[Rational](right))

    def finish(self, var partial: Self.T) raises -> Self.T:
        return partial^


@always_inline
def _before[T: ImplicitlyCopyable & Deinitable, maximum: Bool](candidate: T, best: T) raises -> Bool:
    """Whether `candidate` replaces `best`; ties keep the earlier value, and a
    Float NaN, once reached, stays (numpy's `maximum` folded in order)."""
    comptime if T == Integer:
        ref a = rebind[Integer](candidate)
        ref b = rebind[Integer](best)
        return a > b if maximum else a < b
    elif T == Float:
        ref a = rebind[Float](candidate)
        ref b = rebind[Float](best)
        if b.is_nan():
            return False
        if a.is_nan():
            return True
        return a > b if maximum else a < b
    else:
        var order = rebind[Rational](candidate)._compare(rebind[Rational](best))
        return order > 0 if maximum else order < 0


@fieldwise_init
struct _ExtremeFold[T: ImplicitlyCopyable & Deinitable, maximum: Bool, checked: Bool, sparse: Bool = False](_Fold):
    """The earliest least (or greatest) value."""

    comptime compressed = Self.sparse
    comptime Element = Self.T
    comptime Partial = Self.T
    comptime Result = Self.T
    var fail: Int

    def fold(self, lanes: _Lanes[Self.T, Self.compressed], j: Int, start: Int, end: Int, opening: Bool) raises -> Self.T:
        if start == end:
            raise _empty_extreme[Self.T](Self.maximum)
        var base = lanes.base(j)
        var best = lanes.at(base, start)
        _reduction_checkpoint[Self.T, Self.checked](start, self.fail)
        for k in lanes.pieces(base, start + 1, end):
            ref candidate = lanes.piece(base, k)
            if _before[Self.T, Self.maximum](candidate, best):
                best = candidate
            _reduction_checkpoint[Self.T, Self.checked](
                k.start, self.fail, k.end - k.start
            )
        return best^

    def combine(self, left: Self.T, right: Self.T, lanes: _Lanes[Self.T, Self.compressed], j: Int, k: Int) raises -> Self.T:
        return right if _before[Self.T, Self.maximum](right, left) else left

    def finish(self, var partial: Self.T) raises -> Self.T:
        return partial^


@fieldwise_init
struct _BallExtremeFold[maximum: Bool, sparse: Bool = False](_Fold):
    """The ball of the greatest (or least) value over all points of a lane's
    balls, folded with `maximum` (or `minimum`) in order."""

    comptime compressed = Self.sparse
    comptime Element = Ball
    comptime Partial = Ball
    comptime Result = Ball

    def fold(self, lanes: _Lanes[Ball, Self.compressed], j: Int, start: Int, end: Int, opening: Bool) raises -> Ball:
        if start == end:
            raise _empty_extreme[Ball](Self.maximum)
        var base = lanes.base(j)
        var best = lanes.at(base, start)
        for k in lanes.pieces(base, start + 1, end):
            ref value = lanes.piece(base, k)
            # A Ball pair may round outwards. Skip repetitions only after
            # the exact same input pair has produced an unchanged result.
            for _ in range(k.end - k.start):
                var updated = self.pair(best, value)
                comptime if Self.compressed:
                    if updated.same_representation(best):
                        break
                best = updated^
        return best^

    def combine(self, left: Ball, right: Ball, lanes: _Lanes[Ball, Self.compressed], j: Int, k: Int) raises -> Ball:
        return self.pair(left, right)

    def finish(self, var partial: Ball) raises -> Ball:
        return partial^

    def pair(self, left: Ball, right: Ball) raises -> Ball:
        comptime if Self.maximum:
            return _ball_maximum(left, right)
        else:
            return _ball_minimum(left, right)


@fieldwise_init
struct _Indexed[T: ImplicitlyCopyable & Deinitable](ImplicitlyCopyable, Deinitable):
    """A value and its position in its lane."""

    var value: Self.T
    var index: Int


@fieldwise_init
struct _ArgExtremeFold[T: ImplicitlyCopyable & Deinitable, maximum: Bool, sparse: Bool = False](_Fold):
    """The position of the earliest greatest (or least) value of each lane."""

    comptime compressed = Self.sparse
    comptime Element = Self.T
    comptime Partial = _Indexed[Self.T]
    comptime Result = Integer

    def fold(self, lanes: _Lanes[Self.T, Self.compressed], j: Int, start: Int, end: Int, opening: Bool) raises -> _Indexed[Self.T]:
        if start == end:
            raise _empty_extreme[Self.T](Self.maximum, True)
        var base = lanes.base(j)
        var best = _Indexed[Self.T](lanes.at(base, start), start)
        for k in lanes.pieces(base, start + 1, end):
            ref candidate = lanes.piece(base, k)
            if _before[Self.T, Self.maximum](candidate, best.value):
                best = _Indexed[Self.T](candidate, k.start)
        return best^

    def combine(self, left: _Indexed[Self.T], right: _Indexed[Self.T], lanes: _Lanes[Self.T, Self.compressed], j: Int, k: Int) raises -> _Indexed[Self.T]:
        return right if _before[Self.T, Self.maximum](right.value, left.value) else left

    def finish(self, var partial: _Indexed[Self.T]) raises -> Integer:
        return Integer(partial.index)


@fieldwise_init
struct _IntegerDotFold[checked: Bool](_Fold):
    """Exact Integer dot products: the right operand is a second set of lanes."""

    comptime Element = Integer
    comptime Partial = Integer
    comptime Result = Integer
    var fail: Int
    var right: _Lanes[Integer]

    def fold(self, lanes: _Lanes[Integer], j: Int, start: Int, end: Int, opening: Bool) raises -> Integer:
        var base = lanes.base(j)
        var other = self.right.base(j)
        var products = _IntegerTotal[True]()
        for k in range(start, end):
            products.add_product(lanes.at(base, k), self.right.at(other, k))
            _reduction_checkpoint[Integer, Self.checked](k, self.fail)
        return products^.finish()

    def combine(self, left: Integer, right: Integer, lanes: _Lanes[Integer], j: Int, k: Int) raises -> Integer:
        return left + right

    def finish(self, var partial: Integer) raises -> Integer:
        return partial^


def _exact_fold[operation: Int, V: _UnaryBatch](
    values: V, axes: List[Int], every: Bool, keepdims: Bool,
    fail: Int = -1,
) raises -> V:
    """Sum (0), product (1), minimum (2) or maximum (3) of an exact batch.

    Failure injection uses the same lane scheduler and arithmetic kernels.
    Only the checked specialization includes element checkpoints.
    """
    if fail < 0:
        return _run_exact_fold[operation, False](values, axes, every, keepdims, fail)
    return _run_exact_fold[operation, True](values, axes, every, keepdims, fail)


def _run_exact_fold[operation: Int, checked: Bool, V: _UnaryBatch](
    values: V, axes: List[Int], every: Bool, keepdims: Bool, fail: Int,
) raises -> V:
    comptime T = V.Element
    comptime assert T == Integer or T == Rational, "Exact reductions require Integer or Rational elements."
    comptime compressed = _Sparse[V]
    # A sparse product must check the whole lane for zero before raising a
    # nonzero fill to a potentially enormous power. Split only dense lanes.
    comptime if operation == 0:
        comptime if T == Integer:
            var kernel = _IntegerSumFold[checked, compressed](fail)
            return rebind_var[V](_reduce_lanes(kernel, values, axes, every, keepdims, not compressed))
        else:
            var kernel = _RationalSumFold[checked, compressed](fail)
            return rebind_var[V](_reduce_lanes(kernel, values, axes, every, keepdims, not compressed))
    elif operation == 1:
        var kernel = _ProductFold[T, checked, compressed](fail)
        return rebind_var[V](_reduce_lanes(kernel, values, axes, every, keepdims, not compressed))
    else:
        var kernel = _ExtremeFold[T, operation == 3, checked, compressed](fail)
        return rebind_var[V](_reduce_lanes(kernel, values, axes, every, keepdims, not compressed))


def _integer_dot(left: Batch[Integer], right: Batch[Integer], fail: Int = -1) raises -> Integer:
    """Check lengths once, then read both operands in logical order."""
    if left.size() != right.size():
        raise Error(String(
            "Cannot compute integer dot product for lengths ", left.size(),
            " and ", right.size(), "; use equal-length batches.",
            " No truncation or broadcasting is performed.",
            " The destination is unchanged.",
        ))
    if fail < 0:
        return _run_integer_dot[False](left, right, fail)
    return _run_integer_dot[True](left, right, fail)


def _run_integer_dot[checked: Bool](left: Batch[Integer], right: Batch[Integer], fail: Int) raises -> Integer:
    var plan = _LanePlan.over(right._layout[], List[Int](), True)
    var kernel = _IntegerDotFold[checked](fail, _Lanes[Integer](right, plan^))
    return _reduce_lanes(kernel, left, List[Int](), True, False, True).item()
