"""Exact and approximate reductions through family-specific arithmetic adapters."""

from std.builtin.rebind import downcast
from ..common._traits import _BatchElement
from ..integer.value import Integer
from ..rational.value import Rational
from ..float.value import Float
from ..float.context import ArithmeticContext, FloatFormat
from ..float._rounding import _RoundedBinary
from ..float._reductions import _dot_float
from ..complex.value import Complex
from ..ball.value import Ball, _BallArgument
from ..float._arithmetic import _FloatArgument
from ..complex._input import _ComplexArgument
from ..ball.context import BallContext
from ..complex_ball.value import ComplexBall
from ..integer.math import add as _integer_add, multiply as _integer_multiply
from ..rational.math import add as _rational_add, multiply as _rational_multiply
from ..float.math import add as _float_add, multiply as _float_multiply
from ..complex.math import add as _complex_add, multiply as _complex_multiply
from ..ball.math import add as _ball_add, multiply as _ball_multiply
from ..complex_ball.math import add as _complex_ball_add, multiply as _complex_ball_multiply
from .lift import lift
from ..complex.context import ComplexContext, _ComplexContextArgument
from ..complex.status import ComplexStatus
from ..complex._reductions import _dot_complex
from ._float_folds import _ComplexSumFold, _FloatSumFold
from ._lanes import _LaneKernel, _LanePlan, _Lanes, _ReduceAxes, _reduce_lanes
from ..complex._ordered_reductions import _ComplexOrderedReduction
from ..float._ordered_reductions import _FloatOrderedReduction
from ._reduce_exec import _DotInputs, _execute_reduction
from ._exact_reduce import _ExactReduction, _exact_fold, _integer_dot, _ExtremeFold, _ArgExtremeFold, _BallExtremeFold
from ._layout import _FlatLayout
from std.memory import ArcPointer
from .sparse import _Sparse, _Stored, SparseBatch
from ._array import _default_format
from .value import Batch, _UnaryBatch, _Sum, _rational_operand, _float_operand, _complex_operand
from ..rational._reductions import _dot_rational


comptime _ExactBatch[T: AnyType] = T == Batch[Integer] or T == Batch[Rational]


struct _ReductionType[T: ImplicitlyCopyable]:
    """The result of reducing one exact batch."""

    comptime Value = Rational if Self.T == Batch[Rational] else Integer


struct _SumType[T: ImplicitlyCopyable]:
    comptime Value = (
        Complex if Self.T == Batch[Complex] else
        Float if Self.T == Batch[Float] else _ReductionType[Self.T].Value
    )


struct _DotType[A: ImplicitlyCopyable, B: ImplicitlyCopyable]:
    # Only the result family follows elementwise multiplication. Dot keeps
    # exact products until the final rounding, unlike dot_sequential.
    comptime Value = _Sum[_SumType[Self.A].Value, _SumType[Self.B].Value]


def _reduce[
    operation: Int, T: ImplicitlyCopyable
](values: T, fail_after_element: Int = -1) raises -> Integer:
    comptime assert T == Batch[Integer], (
        "Integer reductions require Batch[Integer]; construct"
        " Batch[Integer](values) from an integer iterable first."
    )
    ref batch = rebind[Batch[Integer]](values)
    comptime if operation == 1:
        # Preserve the early zero shortcut, including its checkpoint behavior.
        for i in range(len(batch)):
            if not batch._owner[][batch._layout[].position(i)]:
                return Integer()
    return _exact_fold[operation](batch, List[Int](), True, False, fail_after_element).item()


def _reduce_exact[
    operation: Int, T: ImplicitlyCopyable
](values: T, fail: Int = -1) raises -> _ReductionType[T].Value:
    comptime if T == Batch[Rational]:
        return _exact_fold[operation](rebind[Batch[Rational]](values), List[Int](), True, False, fail).item()
    else:
        return _reduce[operation](values, fail)


def _formats[V: _UnaryBatch](values: V) -> Tuple[FloatFormat, FloatFormat]:
    comptime if _Sparse[V]:
        comptime E = downcast[V.Element, _BatchElement & ImplicitlyCopyable & Deinitable]
        ref source = rebind[SparseBatch[E]](values)
        if case .some(formats) = source._owner[].defaults:
            return formats[]
        return (_default_format(), _default_format())
    else:
        ref batch = rebind[Batch[V.Element]](values)
        return (batch._real_format, batch._imag_format)


def sum[T: _UnaryBatch](values: T) raises -> T.Element:
    """Sum every element exactly.

    Integer and Rational sums are exact. Float and Complex sums add the stored
    values exactly and round once, per component for Complex, so the result does
    not depend on the order of the elements. An empty sum is zero.

    Parameters:
        T: The batch type.

    Args:
        values: A dense or sparse batch, or a selection of one.

    Returns:
        The total, in the element family.

    Raises:
        When Float formats have different exponent bounds without a context, or on
        a checked size error.

    Examples:
        ```mojo
        from apn_mojo import Batch, Integer, batch

        var xs = Batch[Integer]([1, 2, 3, 4])
        print(batch.sum(xs))  # => 10
        ```
    """
    return _sum_lanes(values, List[Int](), True, False)[0]


def _sum_lanes[T: _UnaryBatch](
    values: T, axes: List[Int], every: Bool, keepdims: Bool,
    context: _ComplexContextArgument = _ComplexContextArgument(),
) raises -> T:
    comptime if T.Element == Integer or T.Element == Rational:
        return _exact_fold[0](values, axes, every, keepdims)
    elif T.Element == Complex:
        var formats = _formats(values)
        var kernel = _ComplexSumFold[_Sparse[T]](context, formats[0], formats[1])
        return rebind_var[T](_reduce_lanes(kernel, values, axes, every, keepdims, True))
    else:
        comptime assert T.Element == Float, "Sum requires Integer, Rational, Float or Complex elements."
        var real: Optional[ArithmeticContext] = context.value().real() if context else None
        var kernel = _FloatSumFold[_Sparse[T]](real, _formats(values)[0])
        return rebind_var[T](_reduce_lanes(kernel, values, axes, every, keepdims, True))


def _uniform_reduction_context[
    C: ImplicitlyCopyable
](context: C) -> Optional[ArithmeticContext]:
    comptime if C == ArithmeticContext:
        return rebind[ArithmeticContext](context)
    elif C == Optional[ArithmeticContext]:
        return rebind[Optional[ArithmeticContext]](context)
    else:
        comptime assert C == NoneType or C == type_of(None), (
            "Uniform reduction contexts require ArithmeticContext or None; use"
            " ComplexContext only with a Complex batch."
        )
        return None


def _complex_reduction_context[
    C: ImplicitlyCopyable
](context: C) -> _ComplexContextArgument:
    comptime if C == ComplexContext:
        return _ComplexContextArgument(rebind[ComplexContext](context))
    elif C == Optional[ComplexContext]:
        return _ComplexContextArgument(
            rebind[Optional[ComplexContext]](context)
        )
    elif C == _ComplexContextArgument:
        return rebind[_ComplexContextArgument](context)
    else:
        return _ComplexContextArgument(_uniform_reduction_context(context))


def sum[T: _UnaryBatch, C: ImplicitlyCopyable](values: T, *, context: C) raises -> T.Element:
    """Sum a Float or Complex batch exactly and round once with `context`."""
    return _sum_lanes(values, List[Int](), True, False, _sum_context[T](context))[0]


def prod[T: _UnaryBatch](values: T) raises -> T.Element:
    """The exact product of every element.

    Parameters:
        T: The batch type, of Integers or Rationals.

    Args:
        values: A dense or sparse batch, or a selection of one.

    Returns:
        The product; an empty product is one.

    Raises:
        Only on a checked size error.

    Examples:
        ```mojo
        from apn_mojo import Batch, Integer, batch

        print(batch.prod(Batch[Integer]([2, 3, 4])))  # => 24
        ```
    """
    comptime if _Sparse[T]:
        return _exact_fold[1](values, List[Int](), True, False)[0]
    else:
        return rebind[T.Element](_reduce_exact[1](values))


def _extreme_lanes[maximum: Bool, T: _UnaryBatch](
    values: T, axes: List[Int], every: Bool, keepdims: Bool,
) raises -> T:
    comptime E = T.Element
    comptime if E == Ball:
        var kernel = _BallExtremeFold[maximum, _Sparse[T]]()
        return rebind_var[T](_reduce_lanes(kernel, values, axes, every, keepdims, True))
    else:
        comptime assert E == Integer or E == Rational or E == Float, (
            "max and min take Integer, Rational, Float or Ball batches; complex values have no order."
        )
        var kernel = _ExtremeFold[E, maximum, False, _Sparse[T]](-1)
        return rebind_var[T](_reduce_lanes(kernel, values, axes, every, keepdims, True))


def min[T: _UnaryBatch](values: T) raises -> T.Element:
    """The least element (numpy's `min`).

    Integers and Rationals compare exactly; a Float batch gives the first
    least element, or its first NaN; a Ball batch gives the ball of the least
    value over all points of its balls.

    Parameters:
        T: The batch type.

    Args:
        values: A dense or sparse batch, or a selection of one.

    Returns:
        The least value.

    Raises:
        When the batch is empty; check `len(values)` first.

    Examples:
        ```mojo
        from apn_mojo import Batch, Integer, batch

        print(batch.min(Batch[Integer]([4, 1, 9, 2])))  # => 1
        ```
    """
    return _extreme_lanes[False](values, List[Int](), True, False)[0]


def max[T: _UnaryBatch](values: T) raises -> T.Element:
    """The greatest element (numpy's `max`).

    Integers and Rationals compare exactly; a Float batch gives the first
    greatest element, or its first NaN; a Ball batch gives the ball of the
    greatest value over all points of its balls.

    Parameters:
        T: The batch type.

    Args:
        values: A dense or sparse batch, or a selection of one.

    Returns:
        The greatest value.

    Raises:
        When the batch is empty; check `len(values)` first.

    Examples:
        ```mojo
        from apn_mojo import Batch, Integer, batch

        print(batch.max(Batch[Integer]([4, 1, 9, 2])))  # => 9
        ```
    """
    return _extreme_lanes[True](values, List[Int](), True, False)[0]


def _arg_lanes[maximum: Bool, T: _UnaryBatch](
    values: T, axes: List[Int], every: Bool, keepdims: Bool,
) raises -> _Stored[T, Integer]:
    comptime E = T.Element
    comptime assert E == Integer or E == Rational or E == Float, (
        "argmax and argmin take Integer, Rational or Float batches; balls and complex values have no order."
    )
    var kernel = _ArgExtremeFold[E, maximum, _Sparse[T]]()
    return _reduce_lanes(kernel, values, axes, every, keepdims, True)


def _arg_index[maximum: Bool, T: _UnaryBatch](values: T) raises -> Integer:
    var result = _arg_lanes[maximum](values, List[Int](), True, False)
    comptime if _Sparse[T]:
        return rebind[SparseBatch[Integer]](result)[0]
    else:
        return rebind[Batch[Integer]](result).item()


def argmin[T: _UnaryBatch](values: T) raises -> Integer:
    """The row-major index of the first least element (numpy's `argmin`);
    of the first NaN in a Float batch.

    Parameters:
        T: The batch type.

    Args:
        values: A dense or sparse batch, or a selection of one.

    Returns:
        The flat index.

    Raises:
        When the batch is empty.

    Examples:
        ```mojo
        from apn_mojo import Batch, Integer, batch

        print(batch.argmin(Batch[Integer]([4, 1, 9, 2])))  # => 1
        ```
    """
    return _arg_index[False](values)


def argmax[T: _UnaryBatch](values: T) raises -> Integer:
    """The row-major index of the first greatest element (numpy's `argmax`);
    of the first NaN in a Float batch.

    Parameters:
        T: The batch type.

    Args:
        values: A dense or sparse batch, or a selection of one.

    Returns:
        The flat index.

    Raises:
        When the batch is empty.

    Examples:
        ```mojo
        from apn_mojo import Batch, Integer, batch

        print(batch.argmax(Batch[Integer]([4, 1, 9, 2])))  # => 2
        ```
    """
    return _arg_index[True](values)


def _dot_operand[T: ImplicitlyCopyable](values: T) -> Batch[Integer]:
    comptime assert T == Batch[Integer], (
        "Integer dot products require integer batches; construct"
        " Batch[Integer](values) from an integer iterable first."
    )
    return rebind[Batch[Integer]](values)


def _dot[
    A: ImplicitlyCopyable, B: ImplicitlyCopyable
](
    a: A,
    b: B,
    fail_after_element: Int = -1,
) raises -> Integer:
    return _integer_dot(_dot_operand(a), _dot_operand(b), fail_after_element)


def _check_float_dot_operands[A: ImplicitlyCopyable, B: ImplicitlyCopyable]():
    comptime assert _DotType[A, B].Value == Float, (
        "Float dot contexts require at least one Float batch;"
        " omit these options for exact Integer/Rational dot products."
    )
    comptime assert (A == Batch[Float] or _ExactBatch[A]) and (
        B == Batch[Float] or _ExactBatch[B]
    ), (
        "Float dot requires two numeric batches; pack"
        " scalar/iterable inputs explicitly. No broadcasting is performed."
    )


def _dot_approximate[
    A: ImplicitlyCopyable, B: ImplicitlyCopyable
](
    a: A,
    b: B,
    context: Optional[ArithmeticContext] = None,
    *,
    fail_after_element: Int = -1,
    fail: Bool = False,
) raises -> Float:
    _check_float_dot_operands[A, B]()
    return Float(
        _rounded=_dot_float(
            _float_operand(a),
            _float_operand(b),
            context,
            fail_after_element=fail_after_element,
            fail=fail,
        )
    )


def _check_complex_dot_input[T: ImplicitlyCopyable]():
    comptime assert T == Batch[Complex] or T == Batch[Float] or _ExactBatch[T], (
        "Complex dot/vdot requires two numeric batches; pack"
        " scalar/iterable inputs explicitly. No broadcasting is performed."
    )


def _complex_dot_result[
    A: ImplicitlyCopyable, B: ImplicitlyCopyable
](
    a: A,
    b: B,
    context: _ComplexContextArgument = _ComplexContextArgument(),
    *,
    conjugate: Bool = False,
) raises -> Tuple[Complex, ComplexStatus]:
    comptime assert _DotType[A, B].Value == Complex, (
        "Complex dot/vdot contexts require a Complex batch; use"
        " ArithmeticContext for Float results or omit the context for exact results."
    )
    _check_complex_dot_input[A]()
    _check_complex_dot_input[B]()
    return _dot_complex(
        _complex_operand(a), _complex_operand(b), context, conjugate=conjugate
    )


def dot[
    A: ImplicitlyCopyable, B: ImplicitlyCopyable
](a: A, b: B) raises -> _DotType[A, B].Value:
    """The sum of pairwise products, exactly.

    Elements pair by logical position. Exact families give an exact result; with a
    Float or Complex operand the exact sum of exact products is rounded once.
    Integer and Rational operands may pair with Float or Complex ones.

    Parameters:
        A: The first batch type.
        B: The second batch type.

    Args:
        a: The first batch.
        b: The second batch, of the same length.

    Returns:
        The dot product; two empty batches give zero.

    Raises:
        When the lengths differ.

    Examples:
        ```mojo
        from apn_mojo import Batch, Integer, batch

        var a = Batch[Integer]([1, 2, 3])
        var b = Batch[Integer]([4, 5, 6])
        print(batch.dot(a, b))  # => 32
        ```
    """
    comptime if _DotType[A, B].Value == Complex:
        return rebind[_DotType[A, B].Value](_complex_dot_result(a, b)[0])
    elif _DotType[A, B].Value == Float:
        return rebind[_DotType[A, B].Value](_dot_approximate(a, b))
    else:
        return _dot_exact(a, b)


def dot[
    A: ImplicitlyCopyable, B: ImplicitlyCopyable, C: ImplicitlyCopyable
](a: A, b: B, *, context: C) raises -> _DotType[A, B].Value:
    """The dot product rounded once with `context`."""
    comptime if _DotType[A, B].Value == Complex:
        return rebind[_DotType[A, B].Value](
            _complex_dot_result(a, b, _complex_reduction_context(context))[0]
        )
    else:
        return rebind[_DotType[A, B].Value](
            _dot_approximate(a, b, _uniform_reduction_context(context))
        )


def vdot[
    A: ImplicitlyCopyable, B: ImplicitlyCopyable
](a: A, b: B,) raises -> _DotType[A, B].Value:
    """The dot product with the first operand conjugated.

    For real operands it equals `dot`.

    Parameters:
        A: The first batch type.
        B: The second batch type.

    Args:
        a: The batch to conjugate.
        b: The second batch, of the same length.

    Returns:
        The sum of `conj(a[i]) * b[i]`, rounded once per component.

    Raises:
        When the lengths differ.

    Examples:
        ```mojo
        from apn_mojo import Batch, Complex, batch

        var v = Batch[Complex]([Complex(1, 2), Complex(3, 4)])
        print(batch.vdot(v, v))  # => Complex(30.0, 0.0)
        ```
    """
    comptime if _DotType[A, B].Value == Complex:
        return rebind[_DotType[A, B].Value](
            _complex_dot_result(a, b, conjugate=True)[0]
        )
    else:
        return dot(a, b)


def vdot[
    A: ImplicitlyCopyable, B: ImplicitlyCopyable, C: ImplicitlyCopyable
](a: A, b: B, *, context: C,) raises -> _DotType[A, B].Value:
    """The conjugated dot product rounded once with `context`."""
    comptime if _DotType[A, B].Value == Complex:
        return rebind[_DotType[A, B].Value](
            _complex_dot_result(
                a, b, _complex_reduction_context(context), conjugate=True
            )[0]
        )
    else:
        return dot(a, b, context=context)


def _dot_exact[
    A: ImplicitlyCopyable, B: ImplicitlyCopyable
](a: A, b: B, fail: Int = -1) raises -> _DotType[A, B].Value:
    comptime if _DotType[A, B].Value == Rational:
        comptime assert _ExactBatch[A] and _ExactBatch[B], (
            "Exact dot products require Integer or Rational batches;"
            " construct Batch[Integer](values) or"
            " Batch[Rational](values) from an exact iterable first."
        )
        return rebind[_DotType[A, B].Value](
            _dot_rational(_rational_operand(a), _rational_operand(b), fail)
        )
    else:
        return rebind[_DotType[A, B].Value](_dot(a, b, fail))


def _dot_storage[T: ImplicitlyCopyable](values: T) -> Tuple[Batch[_SumType[T].Value], ArcPointer[_FlatLayout]]:
    """Bind the operand to the full owner. _DotInputs applies the original
    layout to each logical index, so even an irregular view needs no gather.
    """
    var storage = rebind[Batch[_SumType[T].Value]](values)
    var layout = storage._layout
    storage._layout = ArcPointer(_FlatLayout.run(len(storage._owner[]), 0, 1))
    return (storage^, layout^)


def _ordered_exact_dot[
    A: ImplicitlyCopyable, B: ImplicitlyCopyable
](a: A, b: B) raises -> _DotType[A, B].Value:
    comptime assert _ExactBatch[A] and _ExactBatch[B], (
        "Exact reductions require Integer/Rational batches; pack"
        " scalar or iterable inputs explicitly."
    )
    var left, x = _dot_storage(a)
    var right, y = _dot_storage(b)
    var inputs = _DotInputs(_rational_operand(left), _rational_operand(right), x, y)
    var operation = _ExactReduction[_DotType[A, B].Value == Rational, True]()
    return rebind[_DotType[A, B].Value](_execute_reduction[False](operation, inputs))


def _ordered_float_dot[
    A: ImplicitlyCopyable, B: ImplicitlyCopyable
](a: A, b: B, context: Optional[ArithmeticContext]) raises -> _RoundedBinary:
    _check_float_dot_operands[A, B]()
    var left, x = _dot_storage(a)
    var right, y = _dot_storage(b)
    var inputs = _DotInputs(_float_operand(left), _float_operand(right), x, y)
    var operation = _FloatOrderedReduction[True]("dot_sequential", context)
    return _execute_reduction[False](operation, inputs)


def _ordered_complex_dot[
    A: ImplicitlyCopyable, B: ImplicitlyCopyable
](
    a: A, b: B, context: _ComplexContextArgument = _ComplexContextArgument(),
) raises -> Tuple[Complex, ComplexStatus]:
    _check_complex_dot_input[A]()
    _check_complex_dot_input[B]()
    var left, x = _dot_storage(a)
    var right, y = _dot_storage(b)
    var inputs = _DotInputs(_complex_operand(left), _complex_operand(right), x, y)
    var operation = _ComplexOrderedReduction[True]("dot_sequential", context)
    return _execute_reduction[False](operation, inputs)


@fieldwise_init
struct _OrderedFold[T: ImplicitlyCopyable & Deinitable, tree: Bool, sparse: Bool = False](_LaneKernel):
    """One operation per lane, with its own target format and status."""

    comptime compressed = Self.sparse
    comptime Element = Self.T
    comptime Result = Self.T
    var real: FloatFormat
    var imag: FloatFormat
    var context: _ComplexContextArgument

    def reduce_lane(self, lanes: _Lanes[Self.T, Self.compressed], j: Int) raises -> Self.T:
        var base = lanes.base(j)
        comptime name = "sum_tree" if Self.tree else "sum_sequential"
        comptime if Self.T == Complex:
            var operation = _ComplexOrderedReduction[False, Self.compressed](name, self.context)
            operation.real.target = ArithmeticContext(_format_of=self.real)
            operation.imag.target = ArithmeticContext(_format_of=self.imag)
            return rebind[Self.T](_execute_reduction[Self.tree](operation, rebind[type_of(operation).Inputs](lanes), base)[0])
        elif Self.T == Float:
            var context: Optional[ArithmeticContext] = self.context.value().real() if self.context else None
            var operation = _FloatOrderedReduction[False, Self.compressed](name, context)
            operation.target = ArithmeticContext(_format_of=self.real)
            return rebind[Self.T](Float(_rounded=_execute_reduction[Self.tree](operation, rebind[type_of(operation).Inputs](lanes), base)))
        else:
            comptime assert Self.T == Integer or Self.T == Rational
            var operation = _ExactReduction[Self.T == Rational, False]()
            return rebind[Self.T](_execute_reduction[Self.tree](operation, rebind[type_of(operation).Inputs](lanes), base))


def _ordered_sum[tree: Bool, T: _UnaryBatch](
    values: T, context: _ComplexContextArgument = _ComplexContextArgument(),
) raises -> T.Element:
    comptime if _Sparse[T]:
        return _ordered_axes[tree](values, List[Int](), False, True, context)[0]
    else:
        comptime E = T.Element
        ref batch = rebind[Batch[E]](values)
        var lanes = _Lanes[E](batch, _LanePlan.over(batch._layout[], List[Int](), True))
        var kernel = _OrderedFold[E, tree](batch._real_format, batch._imag_format, context)
        return kernel.reduce_lane(lanes, 0)


def _sum_context[T: _UnaryBatch, C: ImplicitlyCopyable](context: C) -> _ComplexContextArgument:
    comptime if T.Element == Complex:
        return _complex_reduction_context(context)
    else:
        comptime assert T.Element == Float, "Sum contexts require Float or Complex elements."
        return _ComplexContextArgument(_uniform_reduction_context(context))


def sum_sequential[T: _UnaryBatch](values: T) raises -> T.Element:
    """Sum in logical order, rounding every step.

    For a reproducible sequence of rounded additions; `sum` rounds once instead.
    Exact families give the exact sum.

    Parameters:
        T: The batch type.

    Args:
        values: A dense or sparse batch, or a selection of one.

    Returns:
        The running sum after the last element.

    Raises:
        On a trapped condition at a step, or mismatched Float formats.

    Examples:
        ```mojo
        from apn_mojo import ArithmeticContext, Batch, Float, FloatFormat, sum_sequential

        var ctx = ArithmeticContext(format=FloatFormat.binary64())
        var xs = Batch[Float]([Float(1, context=ctx), Float(2, context=ctx), Float(3, context=ctx)])
        print(sum_sequential(xs, context=ctx))  # => 6.0
        ```
    """
    return _ordered_sum[False](values)


def sum_sequential[
    T: _UnaryBatch, C: ImplicitlyCopyable
](values: T, *, context: C) raises -> T.Element:
    """Sum in logical order with `context`, rounding every step."""
    return _ordered_sum[False](values, _sum_context[T](context))


def sum_tree[T: _UnaryBatch](values: T) raises -> T.Element:
    """Sum as a fixed binary tree, rounding every step.

    Pairs adjacent elements, padded with zeros to a power of two, so the rounding
    sequence is reproducible and partial sums stay logarithmic in depth.

    Parameters:
        T: The batch type.

    Args:
        values: A dense or sparse batch, or a selection of one.

    Returns:
        The tree sum.

    Raises:
        On a trapped condition at a step, or mismatched Float formats.

    Examples:
        ```mojo
        from apn_mojo import ArithmeticContext, Batch, Float, FloatFormat, sum_tree

        var ctx = ArithmeticContext(format=FloatFormat.binary64())
        var xs = Batch[Float]([Float(1, context=ctx), Float(2, context=ctx), Float(3, context=ctx), Float(4, context=ctx)])
        print(sum_tree(xs, context=ctx))  # => 10.0
        ```
    """
    return _ordered_sum[True](values)


def sum_tree[
    T: _UnaryBatch, C: ImplicitlyCopyable
](values: T, *, context: C) raises -> T.Element:
    """Sum as a fixed binary tree with `context`, rounding every step."""
    return _ordered_sum[True](values, _sum_context[T](context))


def dot_sequential[
    A: ImplicitlyCopyable, B: ImplicitlyCopyable
](a: A, b: B,) raises -> _DotType[A, B].Value:
    """The dot product in logical order, rounding each product and each addition.

    Parameters:
        A: The first batch type.
        B: The second batch type.

    Args:
        a: The first batch.
        b: The second batch, of the same length.

    Returns:
        The running sum after the last pair.

    Raises:
        When the lengths differ, or on a trapped condition at a step.

    Examples:
        ```mojo
        from apn_mojo import ArithmeticContext, Batch, Float, FloatFormat, dot_sequential

        var ctx = ArithmeticContext(format=FloatFormat.binary64())
        var a = Batch[Float]([Float(1, context=ctx), Float(2, context=ctx)])
        var b = Batch[Float]([Float(3, context=ctx), Float(4, context=ctx)])
        print(dot_sequential(a, b, context=ctx))  # => 11.0
        ```
    """
    comptime if _DotType[A, B].Value == Complex:
        return rebind[_DotType[A, B].Value](
            _ordered_complex_dot(a, b)[0]
        )
    elif _DotType[A, B].Value == Float:
        return rebind[_DotType[A, B].Value](
            Float(_rounded=_ordered_float_dot(a, b, None))
        )
    else:
        return _ordered_exact_dot(a, b)


def dot_sequential[
    A: ImplicitlyCopyable, B: ImplicitlyCopyable, C: ImplicitlyCopyable
](a: A, b: B, *, context: C,) raises -> _DotType[A, B].Value:
    """The ordered dot product with `context`."""
    comptime if _DotType[A, B].Value == Complex:
        return rebind[_DotType[A, B].Value](
            _ordered_complex_dot(
                a, b, _complex_reduction_context(context)
            )[0]
        )
    else:
        return rebind[_DotType[A, B].Value](
            Float(
                _rounded=_ordered_float_dot(
                    a, b, _uniform_reduction_context(context)
                )
            )
        )


def sum[T: _UnaryBatch](values: T, *, var axis: _ReduceAxes, keepdims: Bool = False) raises -> T:
    """Sum exactly along an axis or a list of axes, preserving storage type."""
    return _sum_lanes(values, axis.axes, False, keepdims)


def _ordered_axes[tree: Bool, T: _UnaryBatch](
    values: T, axes: List[Int], keepdims: Bool, every: Bool = False,
    context: _ComplexContextArgument = _ComplexContextArgument(),
) raises -> T:
    comptime E = T.Element
    comptime if _Sparse[T] and (E == Integer or E == Rational):
        # Integer and Rational addition is exact for either grouping.
        return _exact_fold[0](values, axes, every, keepdims)
    else:
        comptime assert E == Integer or E == Rational or E == Float or E == Complex, (
            "Ordered sums require Integer, Rational, Float or Complex elements."
        )
        var formats = _formats(values)
        var kernel = _OrderedFold[E, tree, _Sparse[T]](formats[0], formats[1], context)
        return rebind_var[T](_reduce_lanes(kernel, values, axes, every, keepdims, associative=False))


def sum_sequential[T: _UnaryBatch](values: T, *, var axis: _ReduceAxes, keepdims: Bool = False) raises -> T:
    """Left-to-right sums, rounding each step, along an axis or a list of axes."""
    return _ordered_axes[False](values, axis.axes, keepdims)


def sum_tree[T: _UnaryBatch](values: T, *, var axis: _ReduceAxes, keepdims: Bool = False) raises -> T:
    """Fixed binary-tree sums along an axis or a list of axes."""
    return _ordered_axes[True](values, axis.axes, keepdims)


def prod[T: _UnaryBatch](values: T, *, var axis: _ReduceAxes, keepdims: Bool = False) raises -> T:
    """Exact products along an axis or a list of axes."""
    return _exact_fold[1](values, axis.axes, False, keepdims)


def min[T: _UnaryBatch](values: T, *, var axis: _ReduceAxes, keepdims: Bool = False) raises -> T:
    """The least elements along an axis or a list of axes."""
    return _extreme_lanes[False](values, axis.axes, False, keepdims)


def max[T: _UnaryBatch](values: T, *, var axis: _ReduceAxes, keepdims: Bool = False) raises -> T:
    """The greatest elements along an axis or a list of axes."""
    return _extreme_lanes[True](values, axis.axes, False, keepdims)


def argmin[T: _UnaryBatch](values: T, *, axis: Int, keepdims: Bool = False) raises -> _Stored[T, Integer]:
    """The index along `axis` of the first least element of each lane."""
    return _arg_lanes[False](values, [axis], False, keepdims)


def argmax[T: _UnaryBatch](values: T, *, axis: Int, keepdims: Bool = False) raises -> _Stored[T, Integer]:
    """The index along `axis` of the first greatest element of each lane."""
    return _arg_lanes[True](values, [axis], False, keepdims)


# ------------------------------------------------------------ running folds


# Ball folds take a ball context; the others take the context lift takes.
comptime _FoldContext[T: ImplicitlyCopyable & Deinitable] = (
    Optional[BallContext] if T == Ball or T == ComplexBall else _ComplexContextArgument
)


def _running[
    T: ImplicitlyCopyable & Deinitable, //,
    integer: def(Integer, Integer) raises thin -> Integer,
    rational: def(Rational, Rational) raises thin -> Rational,
    real: def(_FloatArgument, _FloatArgument, /, *, context: Optional[ArithmeticContext]) raises thin -> Float,
    complex: def(_ComplexArgument, _ComplexArgument, /, *, context: _ComplexContextArgument) raises thin -> Complex,
    ball: def(_BallArgument, _BallArgument, /, *, context: Optional[BallContext]) raises thin -> Ball,
    complex_ball: def(ComplexBall, ComplexBall, /, *, context: Optional[BallContext]) raises thin -> ComplexBall,
](values: Batch[T], axis: Optional[Int], context: _FoldContext[T]) raises -> Batch[T]:
    """Running folds through `lift(...).accumulate`, over the flattened batch without an axis."""
    var source = values if axis else values.reshape([values.size()])
    var a = axis.value() if axis else 0
    comptime if T == Integer:
        return rebind_var[Batch[T]](lift[integer]().accumulate(source, axis=a, context=rebind[_ComplexContextArgument](context)))
    elif T == Rational:
        return rebind_var[Batch[T]](lift[rational]().accumulate(source, axis=a, context=rebind[_ComplexContextArgument](context)))
    elif T == Float:
        return rebind_var[Batch[T]](lift[real]().accumulate(source, axis=a, context=rebind[_ComplexContextArgument](context)))
    elif T == Complex:
        return rebind_var[Batch[T]](lift[complex]().accumulate(source, axis=a, context=rebind[_ComplexContextArgument](context)))
    elif T == Ball:
        return rebind_var[Batch[T]](lift[ball]().accumulate(source, axis=a, context=rebind[Optional[BallContext]](context)))
    else:
        comptime assert T == ComplexBall, "Running folds take Integer, Rational, Float, Complex or ball elements."
        return rebind_var[Batch[T]](lift[complex_ball]().accumulate(source, axis=a, context=rebind[Optional[BallContext]](context)))


def cumsum[T: ImplicitlyCopyable & Deinitable, //](
    values: Batch[T], *, axis: Optional[Int] = None, context: _FoldContext[T] = _FoldContext[T](),
) raises -> Batch[T]:
    """Running sums along an axis, like `numpy.cumsum`; without an axis, over
    the batch flattened in row-major order.

    Integer and Rational sums are exact. Each Float or Complex sum is the exact
    sum of its elements rounded once, with `context` when given, so the result
    does not depend on how the elements round; ball sums enclose the exact ones.

    Parameters:
        T: The element type, inferred.

    Args:
        values: The batch.
        axis: The axis; negative axes count from the end. None flattens first.
        context: The rounding of Float, Complex and ball sums.

    Returns:
        A batch of the same shape, or a vector without an axis.

    Raises:
        On an invalid axis, or a context for exact elements.

    Examples:
        ```mojo
        from apn_mojo import Batch, Integer, batch

        print(batch.cumsum(Batch[Integer]([1, 2, 3, 4])))  # => [1, 3, 6, 10]
        ```
    """
    return _running[_integer_add, _rational_add, _float_add, _complex_add, _ball_add, _complex_ball_add](
        values, axis, context
    )


def cumprod[T: ImplicitlyCopyable & Deinitable, //](
    values: Batch[T], *, axis: Optional[Int] = None, context: _FoldContext[T] = _FoldContext[T](),
) raises -> Batch[T]:
    """Running products along an axis, like `numpy.cumprod`; without an
    axis, over the batch flattened in row-major order.

    Integer and Rational products are exact. Each Float or Complex product is
    exact and rounded once, so its working size grows with the number of
    factors; ball products enclose the exact ones.

    Parameters:
        T: The element type, inferred.

    Args:
        values: The batch.
        axis: The axis; negative axes count from the end. None flattens first.
        context: The rounding of Float, Complex and ball products.

    Returns:
        A batch of the same shape, or a vector without an axis.

    Raises:
        On an invalid axis, or a context for exact elements.

    Examples:
        ```mojo
        from apn_mojo import Batch, Integer, batch

        print(batch.cumprod(Batch[Integer]([1, 2, 3, 4])))  # => [1, 2, 6, 24]
        ```
    """
    return _running[
        _integer_multiply, _rational_multiply, _float_multiply, _complex_multiply, _ball_multiply,
        _complex_ball_multiply,
    ](values, axis, context)
