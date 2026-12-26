"""Order-independent statistics on the arithmetic batch families.

Collect S = sum(x) and Q = sum(|x|**2) only as needed. Both
are exact until final division, so n*Q - |S|**2 loses no bits even for
nearly constant data. Runs of the same sparse fill contribute by count.
"""

from std.builtin.rebind import downcast
from std.memory import ArcPointer
from ..common._traits import _BatchElement
from ..integer.value import Integer
from ..rational.value import Rational
from ..float.value import Float
from ..float.context import ArithmeticContext, FloatFormat
from ..float._format import _merge_float_formats
from ..float._functions import _sparse_sqrt
from ..float.math import sqrt as _sqrt
from ..float._accumulator import _ExactAccumulator
from ..float._arithmetic import _float_special
from ..float._reductions import _SumFlags, _finish_float_sum
from ..complex.value import Complex
from ..complex.context import _ComplexContextArgument
from .value import _UnaryBatch
from .sparse import _Sparse, _Stored
from ._lanes import _Fold, _Lanes, _ReduceAxes, _reduce_lanes, _reduce_pair_lanes
from ._exact_reduce import _integer_moments, _RationalSumFold
from ._float_folds import _SumState, _observe, _sum_into, _merged
from .reductions import _formats
from ._logsumexp import _logsumexp_lanes

comptime _MEAN = 0
comptime _VARIANCE = 1
comptime _BOTH = 2
comptime _STDDEV = 3
comptime _RMS = 4
comptime _NORM = 5
comptime _SquaresOnly[mode: Int] = mode == _RMS or mode == _NORM
comptime _Root[mode: Int] = mode == _STDDEV or _SquaresOnly[mode]
comptime _Mean[E: ImplicitlyCopyable & Deinitable] = (
    Complex if E == Complex else Float if E == Float else Rational
)
comptime _Variance[E: ImplicitlyCopyable & Deinitable] = (
    Float if E == Float or E == Complex else Rational
)
comptime _StatContext[E: ImplicitlyCopyable & Deinitable] = (
    _ComplexContextArgument if E == Complex else Optional[ArithmeticContext]
)
comptime _Output[mode: Int, A: ImplicitlyCopyable & Deinitable, B: ImplicitlyCopyable & Deinitable] = (
    Tuple[A, B] if mode == _BOTH else A if mode == _MEAN else B
)
comptime _Statistic[V: _UnaryBatch, mode: Int] = (
    _Output[mode, _Stored[V, _Mean[V.Element]], _Stored[V, Float if _Root[mode] else _Variance[V.Element]]]
)


def _check_lane(n: Int, ddof: Int) raises:
    if n == 0:
        raise Error("Cannot compute a statistic over an empty lane. Select a nonempty axis.")
    if n <= ddof:
        raise Error(String("The reduction requires ddof below the lane length. Got ddof=", ddof, " and length ", n, "."))


@fieldwise_init
struct _ExactMoments[E: ImplicitlyCopyable & Deinitable](ImplicitlyCopyable):
    var count: Int
    var total: Self.E
    var squares: Self.E


@fieldwise_init
struct _ExactStatistics[E: ImplicitlyCopyable & Deinitable, mode: Int, sparse: Bool](_Fold):
    comptime Element = Self.E
    comptime compressed = Self.sparse
    comptime partition_by_runs = True
    comptime Partial = _ExactMoments[Self.E]
    comptime Result = _Output[Self.mode, Rational, Float if _Root[Self.mode] else Rational]
    var ddof: Int
    var context: Optional[ArithmeticContext]

    def fold(
        self, lanes: _Lanes[Self.E, Self.sparse], j: Int, start: Int, end: Int, opening: Bool,
    ) raises -> Self.Partial:
        comptime if Self.E == Integer:
            ref data = rebind[_Lanes[Integer, Self.sparse]](lanes)
            var s, q = _integer_moments[
                not _SquaresOnly[Self.mode], Self.mode != _MEAN, False, Self.sparse,
            ](data, j, start, end)
            return Self.Partial(end - start, rebind_var[Self.E](s^), rebind_var[Self.E](q^))
        else:
            ref data = rebind[_Lanes[Rational, Self.sparse]](lanes)
            var base = data.base(j)
            var s = Rational()
            var q = Rational()
            comptime if Self.mode == _MEAN:
                s = _RationalSumFold[False, Self.sparse](-1).fold(data, j, start, end, opening)
            else:
                for piece in data.pieces(base, start, end):
                    ref x = data.piece(base, piece)
                    var n = piece.end - piece.start
                    if x.__bool__():
                        var term = x * Rational(n) if n > 1 else x
                        comptime if not _SquaresOnly[Self.mode]:
                            s = s + term
                        q = q + term * x
            return Self.Partial(end - start, rebind_var[Self.E](s^), rebind_var[Self.E](q^))

    def combine(
        self, left: Self.Partial, right: Self.Partial, lanes: _Lanes[Self.E, Self.sparse], j: Int, k: Int,
    ) raises -> Self.Partial:
        return Self.Partial(
            left.count + right.count,
            left.total if _SquaresOnly[Self.mode] else Self._plus(left.total, right.total),
            Self._plus(left.squares, right.squares),
        )

    @staticmethod
    def _plus(a: Self.E, b: Self.E) raises -> Self.E:
        comptime if Self.E == Integer:
            return rebind_var[Self.E](rebind[Integer](a) + rebind[Integer](b))
        else:
            return rebind_var[Self.E](rebind[Rational](a) + rebind[Rational](b))

    def finish(self, var partial: Self.Partial) raises -> Self.Result:
        comptime if Self.mode != _NORM:
            _check_lane(partial.count, self.ddof)
        var n = Integer(partial.count)
        var mean_value = Rational()
        var second = Rational()
        comptime if Self.E == Integer:
            ref total = rebind[Integer](partial.total)
            ref q = rebind[Integer](partial.squares)
            comptime if Self.mode == _MEAN or Self.mode == _BOTH:
                mean_value = Rational(total, n)
            comptime if Self.mode == _NORM:
                second = Rational(q)
            elif Self.mode == _RMS:
                second = Rational(q, n)
            elif Self.mode != _MEAN:
                second = Rational(n * q - total * total, n * (partial.count - self.ddof))
        else:
            ref total = rebind[Rational](partial.total)
            ref q = rebind[Rational](partial.squares)
            comptime if Self.mode == _MEAN or Self.mode == _BOTH:
                mean_value = total / Rational(n)
            comptime if Self.mode == _NORM:
                second = q
            elif Self.mode == _RMS:
                second = q / Rational(n)
            elif Self.mode != _MEAN:
                second = (Rational(n) * q - total * total) / Rational(n * (partial.count - self.ddof))
        comptime if _Root[Self.mode]:
            return rebind_var[Self.Result](_sqrt(second, context=self.context))
        elif Self.mode == _MEAN:
            return mean_value^
        elif Self.mode == _VARIANCE:
            return rebind_var[Self.Result](second^)
        else:
            return rebind_var[Self.Result]((mean_value^, second^))


@fieldwise_init
struct _FloatMoments[imaginary: Bool, spread: Bool](ImplicitlyCopyable):
    comptime Imag = _SumState if Self.imaginary else NoneType
    comptime Squares = ArcPointer[_ExactAccumulator] if Self.spread else NoneType
    var count: Int
    var real: _SumState
    var imag: Self.Imag
    var squares: Self.Squares


def _add_square(mut total: _ExactAccumulator, x: Float, count: Int) raises:
    if x._kind == 1:
        var square = x._significand * x._significand
        if count != 1:
            square = square * count
        total.add(square, 2 * (Int128(x._exponent) - Int128(x.precision())))


def _component_mean(
    state: _SumState, context: Optional[ArithmeticContext], n: Integer,
) raises -> Float:
    return Float(_rounded=_finish_float_sum(
        state.flags, context, state.flags.format.value(), state.total[], denominator=n,
    ))


@fieldwise_init
struct _FloatStatistics[
    imaginary: Bool, mode: Int, sparse: Bool,
    imag_sum: Bool = imaginary and not _SquaresOnly[mode],
    centered: Bool = mode != _MEAN and not _SquaresOnly[mode],
](_Fold):
    comptime Element = Complex if Self.imaginary else Float
    comptime compressed = Self.sparse
    comptime partition_by_runs = True
    comptime replay_errors = True
    # For rms and norm the primary state accumulates Q directly. No
    # component sums or secondary accumulator are allocated.
    comptime only_squares = _SquaresOnly[Self.mode]
    comptime Partial = _FloatMoments[Self.imag_sum, Self.centered]
    comptime Result = _Output[Self.mode, Self.Element, Float]
    var ddof: Int
    var real: Optional[ArithmeticContext]
    var imag: Optional[ArithmeticContext]
    var empty_format: Optional[FloatFormat]

    def fold(
        self, lanes: _Lanes[Self.Element, Self.sparse], j: Int, start: Int, end: Int, opening: Bool,
    ) raises -> Self.Partial:
        var re = _ExactAccumulator()
        var im = _ExactAccumulator()
        var squares = _ExactAccumulator()
        var real_flags = _SumFlags()
        var imag_flags = _SumFlags()
        var base = lanes.base(j)
        for piece in lanes.pieces(base, start, end):
            var n = piece.end - piece.start
            ref x = lanes.piece(base, piece)
            comptime if Self.only_squares:
                comptime if Self.imaginary:
                    _observe(x._real, piece.start, self.real, real_flags)
                    _observe(x._imag, piece.start, self.real, real_flags)
                    _add_square(re, x._real, n)
                    _add_square(re, x._imag, n)
                else:
                    _observe(x, piece.start, self.real, real_flags)
                    _add_square(re, x, n)
            elif Self.imaginary:
                _sum_into(x._real, piece.start, self.real, real_flags, re, n)
                _sum_into(x._imag, piece.start, self.imag, imag_flags, im, n)
                comptime if Self.centered:
                    _add_square(squares, x._real, n)
                    _add_square(squares, x._imag, n)
            else:
                _sum_into(x, piece.start, self.real, real_flags, re, n)
                comptime if Self.centered:
                    _add_square(squares, x, n)
        var im_state: Self.Partial.Imag
        var spread: Self.Partial.Squares
        comptime if Self.imag_sum:
            im_state = _SumState(imag_flags, ArcPointer(im^))
        else:
            im_state = None
        comptime if Self.centered:
            spread = ArcPointer(squares^)
        else:
            spread = None
        return Self.Partial(end - start, _SumState(real_flags, ArcPointer(re^)), im_state, spread)

    def combine(
        self, left: Self.Partial, right: Self.Partial, lanes: _Lanes[Self.Element, Self.sparse], j: Int, k: Int,
    ) raises -> Self.Partial:
        var real = _merged(left.real, right.real, self.real)
        var im_state: Self.Partial.Imag
        var spread: Self.Partial.Squares
        comptime if Self.imag_sum:
            im_state = _merged(left.imag, right.imag, self.imag)
        else:
            im_state = None
        comptime if Self.centered:
            var squares = _ExactAccumulator()
            squares.merge(left.squares[])
            squares.merge(right.squares[])
            spread = ArcPointer(squares^)
        else:
            spread = None
        return Self.Partial(left.count + right.count, real^, im_state, spread)

    def _mean(self, partial: Self.Partial, n: Integer) raises -> Self.Element:
        comptime assert Self.mode == _MEAN or Self.mode == _BOTH
        var real = _component_mean(partial.real, self.real, n)
        comptime if Self.imaginary:
            comptime assert Self.imag_sum
            return Complex(_real=real^, _imag=_component_mean(partial.imag, self.imag, n))
        else:
            return real^

    def _second(self, partial: Self.Partial, n: Integer) raises -> Float:
        comptime assert Self.mode != _MEAN
        var flags = partial.real.flags
        comptime if Self.imag_sum:
            flags.merge(partial.imag.flags, self.real)
        if not flags.format:
            # Only a norm can reduce an empty lane.
            flags.format = self.empty_format
        var target = self.real.value() if self.real else ArithmeticContext(_format_of=flags.format.value())
        if flags.positive_infinity or flags.negative_infinity:
            comptime if Self.only_squares:
                return Float(_rounded=_float_special(2, False, 0, target, False))
            else:
                return Float(_rounded=_float_special(3, False, 16, target, False))
        if flags.nan:
            return Float(_rounded=_float_special(3, False, 0, target, False))
        comptime if Self.only_squares:
            var denominator = n if Self.mode == _RMS else Integer(1)
            return Float(_rounded=_sparse_sqrt(partial.real.total[].magnitude(), target, denominator))
        else:
            var centered = _ExactAccumulator()
            comptime assert Self.centered
            centered.add_scaled_magnitude(partial.squares[], n)
            centered.subtract_square(partial.real.total[])
            comptime if Self.imag_sum:
                centered.subtract_square(partial.imag.total[])
            var denominator = n * (partial.count - self.ddof)
            comptime if Self.mode == _STDDEV:
                return Float(_rounded=_sparse_sqrt(centered.magnitude(), target, denominator))
            else:
                return Float(_rounded=centered.magnitude().rounded(target, denominator=denominator))

    def finish(self, var partial: Self.Partial) raises -> Self.Result:
        comptime if Self.mode != _NORM:
            _check_lane(partial.count, self.ddof)
        var n = Integer(partial.count)
        comptime if Self.mode == _MEAN:
            return self._mean(partial, n)
        elif Self.mode == _BOTH:
            return rebind_var[Self.Result]((self._mean(partial, n), self._second(partial, n)))
        else:
            return self._second(partial, n)


def _statistics[
    V: _UnaryBatch, //, mode: Int,
](
    values: V, axes: List[Int], every: Bool, keepdims: Bool, ddof: Int, context: _StatContext[V.Element],
) raises -> _Statistic[V, mode]:
    if ddof < 0:
        raise Error("The reduction requires a nonnegative ddof.")
    comptime E = V.Element
    comptime assert E == Integer or E == Rational or E == Float or E == Complex, (
        "Statistical reductions require Integer, Rational, Float or Complex elements."
    )
    comptime exact = E == Integer or E == Rational
    comptime Kernel = (
        _ExactStatistics[E, mode, _Sparse[V]] if exact else _FloatStatistics[E == Complex, mode, _Sparse[V]]
    )
    var kernel: Kernel
    comptime if exact:
        var target = rebind[Optional[ArithmeticContext]](context)
        comptime if _Root[mode]:
            if not target:
                raise Error("Integer and Rational roots require an explicit ArithmeticContext. Pass context=ArithmeticContext().")
        else:
            if target:
                raise Error("Integer and Rational statistics are exact. Omit context or convert to Float first.")
        kernel = rebind_var[Kernel](_ExactStatistics[E, mode, _Sparse[V]](ddof, target))
    else:
        var real: Optional[ArithmeticContext] = None
        var imag: Optional[ArithmeticContext] = None
        var empty: Optional[FloatFormat] = None
        comptime if E == Complex:
            var c = rebind[_ComplexContextArgument](context)
            if c:
                real = c.value().real()
                imag = c.value().imag()
        else:
            real = rebind[Optional[ArithmeticContext]](context)
        comptime if mode == _NORM:
            if not real:
                var defaults = _formats(values)
                empty = defaults[0]
                comptime if E == Complex:
                    empty = _merge_float_formats(empty, defaults[1])
        kernel = rebind_var[Kernel](_FloatStatistics[E == Complex, mode, _Sparse[V]](ddof, real, imag, empty))
    comptime if mode == _BOTH:
        comptime A = downcast[_Mean[E], _BatchElement & ImplicitlyCopyable & Deinitable]
        comptime B = downcast[_Variance[E], _BatchElement & ImplicitlyCopyable & Deinitable]
        return rebind_var[_Statistic[V, mode]](_reduce_pair_lanes[A, B](kernel, values, axes, every, keepdims))
    else:
        return rebind_var[_Statistic[V, mode]](_reduce_lanes(kernel, values, axes, every, keepdims, True))


def mean[T: _UnaryBatch](
    values: T, *, context: _StatContext[T.Element] = _StatContext[T.Element](),
) raises -> _Mean[T.Element]:
    """Compute the arithmetic mean, rounding only the final quotient.

    Parameters:
        T: The inferred dense or sparse batch type.

    Args:
        values: An Integer, Rational, Float or Complex batch.
        context: The rounding context for Float or Complex inputs. Omit it for exact inputs.

    Returns:
        An exact Rational for Integer or Rational inputs, otherwise a Float or Complex.

    Raises:
        For an empty input, invalid context, incompatible formats, trap or checked size error.

    Examples:
        ```mojo
        from apn_mojo import Batch, Integer, mean

        print(mean(Batch[Integer]([1, 2, 3, 4])))  # => 5/2
        ```
    """
    return rebind_var[_Mean[T.Element]](_statistics[_MEAN](values, List[Int](), True, False, 0, context)[0])


def mean[T: _UnaryBatch](
    values: T, *, var axis: _ReduceAxes, keepdims: Bool = False,
    context: _StatContext[T.Element] = _StatContext[T.Element](),
) raises -> _Stored[T, _Mean[T.Element]]:
    """Compute one arithmetic mean per lane.

    Parameters:
        T: The inferred dense or sparse batch type.

    Args:
        values: An Integer, Rational, Float or Complex batch.
        axis: An axis or list of distinct axes. Negative axes count from the end.
        keepdims: Keep each reduced dimension at length one.
        context: The rounding context for Float or Complex inputs. Omit it for exact inputs.

    Returns:
        A batch with the same storage kind and one scalar mean per lane.
        Integer and Rational inputs give exact Rational means.

    Raises:
        For invalid axes, empty lanes, invalid context, incompatible formats,
        a trapped condition or a checked size error.
    """
    return _statistics[_MEAN](values, axis.axes, False, keepdims, 0, context)


def variance[T: _UnaryBatch](
    values: T, *, ddof: Int = 0, context: _StatContext[T.Element] = _StatContext[T.Element](),
) raises -> _Variance[T.Element]:
    """Divide the sum of squared distances from the exact mean by `n - ddof`.

    Complex distances use the squared magnitude. Only the final result is rounded.
    An infinite input signals invalid and gives NaN. A NaN propagates.

    Parameters:
        T: The inferred dense or sparse batch type.

    Args:
        values: An Integer, Rational, Float or Complex batch.
        ddof: Nonnegative degrees of freedom to subtract. Use one for sample variance.
        context: The Float rounding context or a Complex context whose real component
            controls the result. Omit it for exact inputs.

    Returns:
        A Rational for exact inputs or a Float for Float and Complex inputs.

    Raises:
        For negative ddof, a count at most ddof, invalid context, incompatible
        formats, a trapped condition or a checked size error.

    Examples:
        ```mojo
        from apn_mojo import Batch, Integer, variance

        print(variance(Batch[Integer]([2, 4, 4, 4, 5, 5, 7, 9])))  # => 4
        ```
    """
    return rebind_var[_Variance[T.Element]](_statistics[_VARIANCE](values, List[Int](), True, False, ddof, context)[0])


def variance[T: _UnaryBatch](
    values: T, *, var axis: _ReduceAxes, keepdims: Bool = False, ddof: Int = 0,
    context: _StatContext[T.Element] = _StatContext[T.Element](),
) raises -> _Stored[T, _Variance[T.Element]]:
    """Compute the variance of each lane using its exact mean.

    Parameters:
        T: The inferred dense or sparse batch type.

    Args:
        values: An Integer, Rational, Float or Complex batch.
        axis: An axis or list of distinct axes. Negative axes count from the end.
        keepdims: Keep each reduced dimension at length one.
        ddof: Nonnegative degrees of freedom subtracted from each lane length.
        context: The Float rounding context or a Complex context whose real component
            controls the result. Omit it for exact inputs.

    Returns:
        A batch with the same storage kind. Variances are Rational for exact
        inputs and Float for Float and Complex inputs.

    Raises:
        For invalid axes, negative ddof, a lane length at most ddof, invalid
        context, incompatible formats, a trapped condition or a checked size error.
    """
    return _statistics[_VARIANCE](values, axis.axes, False, keepdims, ddof, context)


def mean_variance[T: _UnaryBatch](
    values: T, *, ddof: Int = 0, context: _StatContext[T.Element] = _StatContext[T.Element](),
) raises -> Tuple[_Mean[T.Element], _Variance[T.Element]]:
    """Compute the mean and variance together in one traversal.

    Each result uses the exact accumulated values. The mean rounds first and
    the variance never uses that rounded mean.

    Parameters:
        T: The inferred dense or sparse batch type.

    Args:
        values: An Integer, Rational, Float or Complex batch.
        ddof: Degrees of freedom subtracted from the count for the variance only.
        context: The rounding context for Float or Complex inputs. Omit it for exact inputs.

    Returns:
        The mean and the real variance, in that order, with the same types as separate calls.

    Raises:
        For invalid degrees of freedom, empty lanes, invalid context, incompatible
        formats, a trapped condition or a checked size error.

    Examples:
        ```mojo
        from apn_mojo import Batch, Integer, mean_variance

        var mv = mean_variance(Batch[Integer]([2, 4, 6]), ddof=1)
        print(mv[0], mv[1])  # => 4 4
        ```
    """
    var pair = _statistics[_BOTH](values, List[Int](), True, False, ddof, context)
    return (rebind_var[_Mean[T.Element]](pair[0][0]), rebind_var[_Variance[T.Element]](pair[1][0]))


def mean_variance[T: _UnaryBatch](
    values: T, *, var axis: _ReduceAxes, keepdims: Bool = False, ddof: Int = 0,
    context: _StatContext[T.Element] = _StatContext[T.Element](),
) raises -> Tuple[_Stored[T, _Mean[T.Element]], _Stored[T, _Variance[T.Element]]]:
    """Compute each lane's mean and variance in one traversal.

    Parameters:
        T: The inferred dense or sparse batch type.

    Args:
        values: An Integer, Rational, Float or Complex batch.
        axis: An axis or list of distinct axes. Negative axes count from the end.
        keepdims: Keep each reduced dimension at length one.
        ddof: Degrees of freedom subtracted from each lane length for the variance only.
        context: The rounding context for Float or Complex inputs. Omit it for exact inputs.

    Returns:
        Mean and variance batches with the same shape and types as separate
        calls. Sparse results keep independent fills.

    Raises:
        For invalid axes or degrees of freedom, empty lanes, invalid context,
        incompatible formats, a trapped condition or a checked size error.
    """
    return _statistics[_BOTH](values, axis.axes, False, keepdims, ddof, context)


def stddev[T: _UnaryBatch](
    values: T, *, ddof: Int = 0, context: _StatContext[T.Element] = _StatContext[T.Element](),
) raises -> Float:
    """Compute the standard deviation of all elements.

    The square root uses the exact variance, including for Complex inputs.
    An infinite observation signals invalid and gives NaN.

    Parameters:
        T: The inferred dense or sparse batch type.

    Args:
        values: An Integer, Rational, Float or Complex batch.
        ddof: Nonnegative degrees of freedom to subtract. Use one for sample deviation.
        context: Required for Integer and Rational inputs. Float and Complex
            inputs use the merged format by default. A ComplexContext selects
            its real component for the result.

    Returns:
        A real Float giving the standard deviation, rounded once.

    Raises:
        For invalid degrees of freedom, empty lanes, missing context on exact inputs,
        incompatible formats, a trapped condition or a checked size error.

    Examples:
        ```mojo
        from apn_mojo import ArithmeticContext, Batch, FloatFormat, Integer, stddev

        var ctx = ArithmeticContext(format=FloatFormat.binary64())
        print(stddev(Batch[Integer]([2, 4, 4, 4, 5, 5, 7, 9]), context=ctx))  # => 2.0
        ```
    """
    return rebind_var[Float](_statistics[_STDDEV](values, List[Int](), True, False, ddof, context)[0])


def stddev[T: _UnaryBatch](
    values: T, *, var axis: _ReduceAxes, keepdims: Bool = False, ddof: Int = 0,
    context: _StatContext[T.Element] = _StatContext[T.Element](),
) raises -> _Stored[T, Float]:
    """Compute the standard deviation along the selected axes.

    The square root uses the exact variance, including for Complex inputs.
    An infinite observation signals invalid and gives NaN.

    Parameters:
        T: The inferred dense or sparse batch type.

    Args:
        values: An Integer, Rational, Float or Complex batch.
        axis: An axis or list of distinct axes. Negative axes count from the end.
        keepdims: Keep each reduced dimension at length one.
        ddof: Nonnegative degrees of freedom to subtract. Use one for sample deviation.
        context: Required for Integer and Rational inputs. Float and Complex
            inputs use the merged format by default. A ComplexContext selects
            its real component for the result.

    Returns:
        A batch of real Float results with the input storage kind, rounded once per lane.

    Raises:
        For invalid axes, invalid degrees of freedom, empty lanes, missing context on exact inputs,
        incompatible formats, a trapped condition or a checked size error.
    """
    return _statistics[_STDDEV](values, axis.axes, False, keepdims, ddof, context)


def rms[T: _UnaryBatch](
    values: T, *, context: _StatContext[T.Element] = _StatContext[T.Element](),
) raises -> Float:
    """Compute the root mean square of all elements.

    The square root uses the exact mean of squared magnitudes. An infinite
    observation gives positive infinity even if a NaN is present.

    Parameters:
        T: The inferred dense or sparse batch type.

    Args:
        values: An Integer, Rational, Float or Complex batch.
        context: Required for Integer and Rational inputs. Float and Complex
            inputs use the merged format by default. A ComplexContext selects
            its real component for the result.

    Returns:
        A real Float giving the root mean square, rounded once.

    Raises:
        For empty lanes, missing context on exact inputs,
        incompatible formats, a trapped condition or a checked size error.

    Examples:
        ```mojo
        from apn_mojo import ArithmeticContext, Batch, FloatFormat, Integer, rms

        var ctx = ArithmeticContext(format=FloatFormat.binary64())
        print(rms(Batch[Integer]([3, 3, 3]), context=ctx))  # => 3.0
        ```
    """
    return rebind_var[Float](_statistics[_RMS](values, List[Int](), True, False, 0, context)[0])


def rms[T: _UnaryBatch](
    values: T, *, var axis: _ReduceAxes, keepdims: Bool = False,
    context: _StatContext[T.Element] = _StatContext[T.Element](),
) raises -> _Stored[T, Float]:
    """Compute the root mean square along the selected axes.

    The square root uses the exact mean of squared magnitudes. An infinite
    observation gives positive infinity even if a NaN is present.

    Parameters:
        T: The inferred dense or sparse batch type.

    Args:
        values: An Integer, Rational, Float or Complex batch.
        axis: An axis or list of distinct axes. Negative axes count from the end.
        keepdims: Keep each reduced dimension at length one.
        context: Required for Integer and Rational inputs. Float and Complex
            inputs use the merged format by default. A ComplexContext selects
            its real component for the result.

    Returns:
        A batch of real Float results with the input storage kind, rounded once per lane.

    Raises:
        For invalid axes, empty lanes, missing context on exact inputs,
        incompatible formats, a trapped condition or a checked size error.
    """
    return _statistics[_RMS](values, axis.axes, False, keepdims, 0, context)


def norm[T: _UnaryBatch](
    values: T, *, context: _StatContext[T.Element] = _StatContext[T.Element](),
) raises -> Float:
    """Compute the Euclidean norm of all elements.

    Take the square root of the sum of squared magnitudes. Empty lanes
    give positive zero. Infinity takes precedence over NaN.

    Parameters:
        T: The inferred dense or sparse batch type.

    Args:
        values: An Integer, Rational, Float or Complex batch.
        context: Required for Integer and Rational inputs. Float and Complex
            inputs use the merged format by default. A ComplexContext selects
            its real component for the result.

    Returns:
        A real Float giving the Euclidean norm, rounded once.

    Raises:
        For missing context on exact inputs,
        incompatible formats, a trapped condition or a checked size error.

    Examples:
        ```mojo
        from apn_mojo import ArithmeticContext, Batch, FloatFormat, Integer, norm

        var ctx = ArithmeticContext(format=FloatFormat.binary64())
        print(norm(Batch[Integer]([3, 4]), context=ctx))  # => 5.0
        ```
    """
    return rebind_var[Float](_statistics[_NORM](values, List[Int](), True, False, 0, context)[0])


def norm[T: _UnaryBatch](
    values: T, *, var axis: _ReduceAxes, keepdims: Bool = False,
    context: _StatContext[T.Element] = _StatContext[T.Element](),
) raises -> _Stored[T, Float]:
    """Compute the Euclidean norm along the selected axes.

    Take the square root of the sum of squared magnitudes. Empty lanes
    give positive zero. Infinity takes precedence over NaN.

    Parameters:
        T: The inferred dense or sparse batch type.

    Args:
        values: An Integer, Rational, Float or Complex batch.
        axis: An axis or list of distinct axes. Negative axes count from the end.
        keepdims: Keep each reduced dimension at length one.
        context: Required for Integer and Rational inputs. Float and Complex
            inputs use the merged format by default. A ComplexContext selects
            its real component for the result.

    Returns:
        A batch of real Float results with the input storage kind, rounded once per lane.

    Raises:
        For invalid axes, missing context on exact inputs,
        incompatible formats, a trapped condition or a checked size error.
    """
    return _statistics[_NORM](values, axis.axes, False, keepdims, 0, context)


def logsumexp[T: _UnaryBatch](
    values: T, *, context: Optional[ArithmeticContext] = None,
) raises -> Float:
    """Compute the natural logarithm of the sum of exponentials, rounded once.

    Negative infinity contributes zero. Empty inputs and all-negative-infinity
    inputs give negative infinity. NaNs propagate before positive infinity.

    Parameters:
        T: The inferred dense or sparse batch type.

    Args:
        values: An Integer, Rational or Float batch of log weights.
        context: The output format, rounding mode, traps and precision budget.
            Required for Integer and Rational inputs.

    Returns:
        A real Float with the correctly rounded logarithm.

    Raises:
        For a missing context on exact inputs, incompatible formats, a trapped
        condition, an exhausted precision budget or a checked size error.

    Examples:
        ```mojo
        from apn_mojo import ArithmeticContext, Batch, Float, FloatFormat, logsumexp

        var ctx = ArithmeticContext(format=FloatFormat.binary64())
        var xs = Batch[Float]([Float(0, context=ctx), Float(0, context=ctx)])
        print(logsumexp(xs, context=ctx).to_string(digits=7))  # => 0.6931472
        ```
    """
    return rebind_var[Float](_logsumexp_lanes(values, List[Int](), True, False, context)[0])


def logsumexp[T: _UnaryBatch](
    values: T, *, var axis: _ReduceAxes, keepdims: Bool = False,
    context: Optional[ArithmeticContext] = None,
) raises -> _Stored[T, Float]:
    """Compute the log of the sum of exponentials along the selected axes.

    Parameters:
        T: The inferred dense or sparse batch type.

    Args:
        values: An Integer, Rational or Float batch of log weights.
        axis: An axis or list of distinct axes. Negative axes count from the end.
        keepdims: Keep each reduced dimension at length one.
        context: The output format, rounding mode, traps and precision budget.
            Required for Integer and Rational inputs.

    Returns:
        A batch of Float results with the input storage kind. Empty lanes
        give negative infinity. Sparse fills contribute by multiplicity.

    Raises:
        For invalid axes, missing context on exact inputs, incompatible formats,
        a trapped condition, an exhausted precision budget or a checked size error.
    """
    return _logsumexp_lanes(values, axis.axes, False, keepdims, context)
