"""Elementwise math for dense and sparse batches.

The package root forwards batch inputs here. Dense operands broadcast through
the shared mapper. Sparse inputs align their exceptions and share scalar
kernels with the dense path. Mixing storage requires explicit conversion.
"""

from ..integer.value import Integer
from ..rational.value import Rational
from ..float.value import Float
from ..complex.value import Complex
from ..ball.value import Ball, _BallArgument
from ..float._arithmetic import _FloatArgument
from ..complex_ball.value import ComplexBall
from ..float.context import ArithmeticContext
from ..ball.context import BallContext
from ..complex.context import ComplexContext, _ComplexContextArgument
from ..common._traits import _MapArgument
from ..common._adapters import _float_riemann, _ball_riemann, _comb_repeated
from ..integer.math import (
    reciprocal as _integer_reciprocal, abs as _integer_abs,
    floor as _integer_floor, ceil as _integer_ceil, trunc as _integer_trunc, round as _integer_round,
    maximum as _integer_maximum, minimum as _integer_minimum, clip as _integer_clip, comb as _integer_comb,
)
from ..rational.math import (
    reciprocal as _rational_reciprocal, abs as _rational_abs,
    floor as _rational_floor, ceil as _rational_ceil, trunc as _rational_trunc, round as _rational_round,
    maximum as _rational_maximum, minimum as _rational_minimum, clip as _rational_clip,
)
from ..float.math import (
    add as _float_add, subtract as _float_subtract, multiply as _float_multiply, divide as _float_divide,
    reciprocal as _float_reciprocal, abs as _float_abs, sqrt as _float_sqrt, pow_int as _float_pow_int,
    floor as _float_floor, ceil as _float_ceil, trunc as _float_trunc, round as _float_round,
    maximum as _float_maximum, minimum as _float_minimum, clip as _float_clip,
)
from ..complex.math import (
    add as _complex_add, subtract as _complex_subtract, multiply as _complex_multiply,
    divide as _complex_divide, reciprocal as _complex_reciprocal, abs as _complex_abs,
    sqrt as _complex_sqrt, pow_int as _complex_pow_int, conjugate as _complex_conjugate,
    real as _complex_real, imag as _complex_imag,
)
from ..ball.math import (
    add as _ball_add, subtract as _ball_subtract, multiply as _ball_multiply, divide as _ball_divide,
    reciprocal as _ball_reciprocal, abs as _ball_abs, sqrt as _ball_sqrt, pow_int as _ball_pow_int,
    maximum as _ball_maximum, minimum as _ball_minimum, clip as _ball_clip,
)
from ..complex_ball.math import (
    add as _complex_ball_add, subtract as _complex_ball_subtract, multiply as _complex_ball_multiply,
    divide as _complex_ball_divide, reciprocal as _complex_ball_reciprocal, abs as _complex_ball_abs,
    pow_int as _complex_ball_pow_int, conjugate as _complex_ball_conjugate, real as _complex_ball_real,
    imag as _complex_ball_imag, angle as _complex_ball_angle,
)
from ..float.elementary import (
    exp as _float_exp, expm1 as _float_expm1, exp2 as _float_exp2, log as _float_log,
    log1p as _float_log1p, log2 as _float_log2, log10 as _float_log10, sin as _float_sin, cos as _float_cos,
    tan as _float_tan, atan as _float_atan, asin as _float_asin, acos as _float_acos, sinh as _float_sinh,
    cosh as _float_cosh, tanh as _float_tanh, asinh as _float_asinh, acosh as _float_acosh,
    atanh as _float_atanh, sin_cos as _float_sin_cos, atan2 as _float_atan2, pow as _float_pow,
    rootn as _float_rootn,
)
from ..ball.elementary import (
    exp as _ball_exp, expm1 as _ball_expm1, exp2 as _ball_exp2, log as _ball_log, log1p as _ball_log1p,
    log2 as _ball_log2, log10 as _ball_log10, sin as _ball_sin, cos as _ball_cos, tan as _ball_tan,
    atan as _ball_atan, asin as _ball_asin, acos as _ball_acos, sinh as _ball_sinh, cosh as _ball_cosh,
    tanh as _ball_tanh, asinh as _ball_asinh, acosh as _ball_acosh, atanh as _ball_atanh,
    sin_cos as _ball_sin_cos, atan2 as _ball_atan2, pow as _ball_pow, rootn as _ball_rootn,
)
from ..complex.elementary import (
    exp as _complex_exp, log as _complex_log, sin as _complex_sin, cos as _complex_cos, tan as _complex_tan,
    sinh as _complex_sinh, cosh as _complex_cosh, tanh as _complex_tanh, asin as _complex_asin,
    acos as _complex_acos, atan as _complex_atan, asinh as _complex_asinh, acosh as _complex_acosh,
    atanh as _complex_atanh, pow as _complex_pow, angle as _complex_angle,
)
from ..complex_ball.elementary import (
    exp as _complex_ball_exp, log as _complex_ball_log, sin as _complex_ball_sin, cos as _complex_ball_cos,
    tan as _complex_ball_tan, sinh as _complex_ball_sinh, cosh as _complex_ball_cosh,
    tanh as _complex_ball_tanh, asin as _complex_ball_asin, acos as _complex_ball_acos,
    atan as _complex_ball_atan, asinh as _complex_ball_asinh, acosh as _complex_ball_acosh,
    atanh as _complex_ball_atanh, sqrt as _complex_ball_sqrt, pow as _complex_ball_pow,
)
from ..float.information import (
    softplus as _float_softplus,
    expit as _float_expit,
    log_expit as _float_log_expit,
    logit as _float_logit,
    entr as _float_entr,
    logaddexp as _float_logaddexp,
    xlogy as _float_xlogy,
    xlog1py as _float_xlog1py,
    rel_entr as _float_rel_entr,
    kl_div as _float_kl_div,
)
from ..ball.information import (
    softplus as _ball_softplus,
    expit as _ball_expit,
    log_expit as _ball_log_expit,
    logit as _ball_logit,
    entr as _ball_entr,
    logaddexp as _ball_logaddexp,
    xlogy as _ball_xlogy,
    xlog1py as _ball_xlog1py,
    rel_entr as _ball_rel_entr,
    kl_div as _ball_kl_div,
)
from ..float.special import (
    gamma as _float_gamma, gammaln as _float_gammaln, digamma as _float_digamma, erf as _float_erf,
    erfc as _float_erfc, erfi as _float_erfi, expi as _float_expi, sici as _float_sici,
    shichi as _float_shichi, fresnel as _float_fresnel, lambertw as _float_lambertw, ndtr as _float_ndtr,
    log_ndtr as _float_log_ndtr, beta as _float_beta, betaln as _float_betaln, poch as _float_poch,
    erfinv as _float_erfinv, ndtri as _float_ndtri, zeta as _float_zeta, polygamma as _float_polygamma,
    hyp1f1 as _float_hyp1f1, gammainc as _float_gammainc, gammaincc as _float_gammaincc,
    hyp2f1 as _float_hyp2f1, betainc as _float_betainc,
)
from ..ball.special import (
    gamma as _ball_gamma, gammaln as _ball_gammaln, digamma as _ball_digamma, erf as _ball_erf,
    erfc as _ball_erfc, erfi as _ball_erfi, expi as _ball_expi, sici as _ball_sici, shichi as _ball_shichi,
    fresnel as _ball_fresnel, lambertw as _ball_lambertw, ndtr as _ball_ndtr, log_ndtr as _ball_log_ndtr,
    beta as _ball_beta, betaln as _ball_betaln, poch as _ball_poch, erfinv as _ball_erfinv,
    ndtri as _ball_ndtri, zeta as _ball_zeta, polygamma as _ball_polygamma, hyp1f1 as _ball_hyp1f1,
    gammainc as _ball_gammainc, gammaincc as _ball_gammaincc, hyp2f1 as _ball_hyp2f1,
    betainc as _ball_betainc,
)
from ._layout import _BroadcastPlan
from .sparse import SparseBatch, sparse_map, _Sparse, _Stored, _map_numeric, _map_aligned
from ._alignment import _Alignment, _AlignedSlots
from ..common._traits import _BatchElement, _MathInput
from std.builtin.rebind import downcast
from .value import _UnaryBatch, Batch, _BatchShape, _ElementOf, _Sum, _Quotient, _broadcast_operand, _plan_pair, _shape_of
from .mask import Mask
from .mapping import vmap, _AxisLevels, _Axes, _Context, _Outputs, _WholeLiteral, _scalar_argument
from .lift import _no_context
from .reductions import _uniform_reduction_context, _complex_reduction_context
from ..integer.math import add as _integer_add, subtract as _integer_subtract, multiply as _integer_multiply, divide as _integer_divide
from ..rational.math import add as _rational_add, subtract as _rational_subtract, multiply as _rational_multiply, divide as _rational_divide


# --------------------------------------------------------- storage and families


comptime _Lifted[V: AnyType] = conforms_to(V, _UnaryBatch)
comptime _Result[
    R: ImplicitlyCopyable & Deinitable, A: AnyType, B: AnyType, D: AnyType = Integer, E: AnyType = Integer,
] = (SparseBatch[downcast[R, _BatchElement & ImplicitlyCopyable & Deinitable]]
     if _Sparse[A] or _Sparse[B] or _Sparse[D] or _Sparse[E] else Batch[R])


def _dense[T: _MathInput & ImplicitlyCopyable & Deinitable, //](
    ref value: T,
) -> ref[value] downcast[T, _MapArgument & ImplicitlyCopyable & Deinitable]:
    return rebind[downcast[T, _MapArgument & ImplicitlyCopyable & Deinitable]](value)


comptime _SparseOf[V: ImplicitlyCopyable & Deinitable] = SparseBatch[
    downcast[_FamilyOf[V], _BatchElement & ImplicitlyCopyable & Deinitable]
]


def _sparse_count[stop: Int, *Vs: ImplicitlyCopyable & Deinitable]() -> Int:
    """Number of sparse operands before an argument, or the width at the end."""
    var count = 0
    comptime for i in range(stop):
        count += Int(_Sparse[Vs[i]])
    return count


def _first_sparse[*Vs: ImplicitlyCopyable & Deinitable]() -> Int:
    var first = len(Vs)
    comptime for i in range(len(Vs)):
        comptime if _Sparse[Vs[i]]:
            first = min(first, i)
    return first


def _align[*Vs: ImplicitlyCopyable & Deinitable](
    values: Tuple[*Vs],
) raises -> _Alignment[_sparse_count[len(Vs), *Vs]()]:
    """Merge shapes first, including every empty axis, then budget and align."""
    var shape = List[Int]()
    comptime for i in range(len(Vs)):
        comptime if _Sparse[Vs[i]]:
            ref data = rebind[_SparseOf[Vs[i]]](values[i])._data[]
            shape = _BroadcastPlan.merge(shape, data.shape)
    comptime first = _first_sparse[*Vs]()
    ref initial = rebind[_SparseOf[Vs[first]]](values[first])._data[]
    var plan = _Alignment[_sparse_count[len(Vs), *Vs]()](shape^, initial)
    comptime for i in range(len(Vs)):
        comptime if _Sparse[Vs[i]]:
            ref data = rebind[_SparseOf[Vs[i]]](values[i])._data[]
            plan.check(_sparse_count[i, *Vs](), data)
    if plan.shared:
        return plan^
    comptime for i in range(len(Vs)):
        comptime if _Sparse[Vs[i]]:
            ref data = rebind[_SparseOf[Vs[i]]](values[i])._data[]
            plan.merge(_sparse_count[i, *Vs](), data.shape, data.size, data.indices())
    return plan^


# Inline the binding path so the mapper reads each slot directly from the row.
@always_inline
def _operand[
    T: ImplicitlyCopyable & Deinitable, position: Int, E: ImplicitlyCopyable & Deinitable,
    *Vs: ImplicitlyCopyable & Deinitable,
](element: E, context: Tuple[*Vs]) raises -> T:
    # The last entry is the scalar context, outside the operand list.
    comptime V = Vs[position]
    comptime Row = _AlignedSlots[_sparse_count[len(Vs) - 1, *Vs]()]
    comptime if not _Sparse[V]:
        return _scalar_argument[T](context[position])
    elif E == Row:
        ref source = rebind[_SparseOf[V]](context[position])
        comptime column = _sparse_count[position, *Vs]()
        var slot = rebind[Row](element).columns[column]
        if slot < 0:
            return _scalar_argument[T](source._owner[].fill.value())
        return _scalar_argument[T](source._read(slot))
    else:
        return _scalar_argument[T](element)


# The family of an argument: a batch's elements, or a scalar's own family.
comptime _FamilyOf[V: ImplicitlyCopyable & Deinitable] = (
    Integer if conforms_to(V, _WholeLiteral)
    else downcast[V, _UnaryBatch].Element if _Sparse[V] else _ElementOf[V]
)
comptime _Batched[V: AnyType] = conforms_to(V, _BatchShape)
comptime _Exact[T: ImplicitlyCopyable & Deinitable] = T == Integer or T == Rational
comptime _Real[T: ImplicitlyCopyable & Deinitable] = _Exact[T] or T == Float
comptime _Balls[T: ImplicitlyCopyable & Deinitable] = T == Ball or T == ComplexBall
# The context that family's functions take.
comptime _ContextOf[T: ImplicitlyCopyable & Deinitable] = (
    Optional[BallContext] if _Balls[T] else _ComplexContextArgument if T == Complex else Optional[ArithmeticContext]
)
# Rounded functions start at Float. A ball needs an enclosure, and a
# complex operand needs both components, even if the other operand is real.
comptime _Joint[A: ImplicitlyCopyable & Deinitable, B: ImplicitlyCopyable & Deinitable] = (
    ComplexBall if A == ComplexBall or B == ComplexBall or (
        (A == Ball or B == Ball) and (A == Complex or B == Complex)
    ) else Ball if A == Ball or B == Ball else Complex if A == Complex or B == Complex else Float
)
comptime _Mapped[T: ImplicitlyCopyable & Deinitable] = _Joint[T, Float]
comptime _Pair[A: ImplicitlyCopyable & Deinitable, B: ImplicitlyCopyable & Deinitable] = _Joint[
    _FamilyOf[A], _FamilyOf[B]
]
comptime _Triple[A: ImplicitlyCopyable & Deinitable, B: ImplicitlyCopyable & Deinitable, C: ImplicitlyCopyable & Deinitable] = (
    _Joint[_Pair[A, B], _FamilyOf[C]]
)
comptime _Quadruple[
    A: ImplicitlyCopyable & Deinitable, B: ImplicitlyCopyable & Deinitable,
    C: ImplicitlyCopyable & Deinitable, D: ImplicitlyCopyable & Deinitable,
] = _Joint[_Pair[A, B], _Pair[C, D]]
# Arithmetic keeps exact families exact: I is the Integer form's result,
# Rational for division. _ExactPair joins families already found, since the
# compiler expands each use of a parameter: _FamilyOf of a joined family would
# repeat the whole join at every use.
comptime _ExactPair[X: ImplicitlyCopyable & Deinitable, Y: ImplicitlyCopyable & Deinitable, I: ImplicitlyCopyable & Deinitable] = (
    _Joint[X, Y] if _Balls[X] or _Balls[Y] else _Quotient[X, Y] if I == Rational else _Sum[X, Y]
)
comptime _Arithmetic[A: ImplicitlyCopyable & Deinitable, B: ImplicitlyCopyable & Deinitable, I: ImplicitlyCopyable & Deinitable] = (
    _ExactPair[_FamilyOf[A], _FamilyOf[B], I]
)
comptime _BallContextType[C: AnyType] = C == BallContext or C == Optional[BallContext]
comptime _ComplexContextType[C: AnyType] = C == ComplexContext or C == Optional[ComplexContext] or C == _ComplexContextArgument
# An explicit context contributes its family to the same rounded join.
comptime _WithContext[F: ImplicitlyCopyable & Deinitable, C: ImplicitlyCopyable] = _Joint[
    F, Ball if _BallContextType[C] else Complex if _ComplexContextType[C] else Float
]
# Magnitudes and angles: Complex gives Float, balls give Ball, others keep their family.
comptime _Magnitude[T: ImplicitlyCopyable & Deinitable] = Ball if _Balls[T] else Float if T == Complex else T


struct _NoContext(Defaultable, ImplicitlyCopyable):
    """The context of a function that takes none for these elements: there is none to give."""

    def __init__(out self):
        pass


comptime _MagnitudeContext[T: ImplicitlyCopyable & Deinitable] = (
    Optional[BallContext] if _Balls[T] else Optional[ArithmeticContext] if T == Complex else _NoContext
)


def _ball_context[C: ImplicitlyCopyable](context: C) -> Optional[BallContext]:
    comptime if C == BallContext:
        return rebind[BallContext](context)
    else:
        comptime assert C == Optional[BallContext], "Ball values take a BallContext."
        return rebind[Optional[BallContext]](context)


# ------------------------------------------------------------- the mapping


def _map_levels(plan: _BroadcastPlan, arguments: List[Bool]) -> _AxisLevels:
    """Map axis zero of each batch repeatedly. Rank zero needs one temporary axis."""
    var rank = max(1, len(plan.shape))
    var levels = _AxisLevels()
    levels.levels = List[_Axes](capacity=rank)
    for _ in range(rank):
        var axes = _Axes()
        axes.uniform = False
        axes.axis = None
        for mapped in arguments:
            axes.values.append(Optional[Int](0) if mapped else None)
        levels.levels.append(axes^)
    levels.listed = True
    return levels^


def _mapped_operand[V: _MapArgument & ImplicitlyCopyable & Deinitable](value: V, plan: _BroadcastPlan) raises -> V:
    comptime if _Batched[V]:
        if not len(plan.shape):
            return _broadcast_operand(value, _BroadcastPlan([1]))
    return _broadcast_operand(value, plan)


def _mapped_result[R: ImplicitlyCopyable & Deinitable](plan: _BroadcastPlan, var result: Batch[R]) raises -> Batch[R]:
    return result^ if len(plan.shape) else result.reshape(plan.shape)


comptime _UnaryResult[V: _UnaryBatch] = _Stored[V, _Mapped[V.Element]]


def _map1[
    V: ImplicitlyCopyable & Deinitable, C: ImplicitlyCopyable & Deinitable & Defaultable,
    R: _BatchElement & ImplicitlyCopyable & Deinitable, X: _UnaryBatch, //,
    function: def(V, /, *, context: C) raises thin -> R,
](source: X, context: C) raises -> _Stored[X, R] where _Context[C]:
    """Use the selected scalar function with the input's storage."""
    comptime if X == Batch[X.Element]:
        ref values = rebind[Batch[X.Element]](source)
        var plan = _BroadcastPlan(values.shape())
        var result = vmap[function](in_axes=_map_levels(plan, [True]))(_mapped_operand(values, plan), context=context)
        return rebind_var[_Stored[X, R]](_mapped_result(plan, rebind_var[Batch[R]](result^)))
    else:
        comptime E = downcast[X.Element, _BatchElement & ImplicitlyCopyable & Deinitable]
        comptime assert X == SparseBatch[E]
        return rebind_var[_Stored[X, R]](sparse_map[function](rebind[SparseBatch[E]](source), context=context))


def _map1_pair[
    V: ImplicitlyCopyable & Deinitable, C: ImplicitlyCopyable & Deinitable & Defaultable,
    R: _BatchElement & ImplicitlyCopyable & Deinitable, X: _UnaryBatch, //,
    function: def(V, /, *, context: C) raises thin -> Tuple[R, R],
](source: X, context: C) raises -> Tuple[_Stored[X, R], _Stored[X, R]] where _Context[C]:
    comptime Pair = Tuple[_Stored[X, R], _Stored[X, R]]
    comptime if X == Batch[X.Element]:
        ref values = rebind[Batch[X.Element]](source)
        var plan = _BroadcastPlan(values.shape())
        var first, second = rebind_var[Tuple[Batch[R], Batch[R]]](
            vmap[function](in_axes=_map_levels(plan, [True]))(_mapped_operand(values, plan), context=context)
        )
        return rebind_var[Pair]((_mapped_result(plan, first^), _mapped_result(plan, second^)))
    else:
        comptime E = downcast[X.Element, _BatchElement & ImplicitlyCopyable & Deinitable]
        comptime assert X == SparseBatch[E]
        return rebind_var[Pair](sparse_map[function](rebind[SparseBatch[E]](source), context=context))


# Exact family declarations take no context; these give them the mapped form.


def _bare1[
    T: ImplicitlyCopyable & Deinitable, R: ImplicitlyCopyable & Deinitable, //, function: def(T) raises thin -> R,
](x: T, /, *, context: _ComplexContextArgument) raises -> R:
    return function(x)


def _bare3[
    T: ImplicitlyCopyable & Deinitable, U: ImplicitlyCopyable & Deinitable, W: ImplicitlyCopyable & Deinitable,
    R: ImplicitlyCopyable & Deinitable, //, function: def(T, U, W) raises thin -> R,
](x: T, y: U, z: W, /, *, context: _ComplexContextArgument) raises -> R:
    return function(x, y, z)


# ----------------------------------------------------------- dispatch by shape


# Each family's declaration is a parameter, so one body serves every function
# of the same shape; the families a function lacks have shapes of their own.


def _unary[
    V: _UnaryBatch, RV: ImplicitlyCopyable & Deinitable, BV: ImplicitlyCopyable & Deinitable,
    CV: ImplicitlyCopyable & Deinitable, KV: ImplicitlyCopyable & Deinitable, //,
    real: def(RV, /, *, context: Optional[ArithmeticContext]) raises thin -> Float,
    ball: def(BV, /, *, context: Optional[BallContext]) raises thin -> Ball,
    complex: def(CV, /, *, context: _ComplexContextArgument) raises thin -> Complex,
    complex_ball: def(KV, /, *, context: Optional[BallContext]) raises thin -> ComplexBall,
](values: V, context: _ContextOf[V.Element]) raises -> _UnaryResult[V]:
    comptime T = V.Element
    comptime if T == ComplexBall:
        return rebind_var[_UnaryResult[V]](_map1[complex_ball](values, rebind[Optional[BallContext]](context)))
    elif T == Complex:
        return rebind_var[_UnaryResult[V]](_map1[complex](values, rebind[_ComplexContextArgument](context)))
    else:
        return _real_unary[real, ball](values, context)


def _real_unary[
    V: _UnaryBatch, RV: ImplicitlyCopyable & Deinitable, BV: ImplicitlyCopyable & Deinitable, //,
    real: def(RV, /, *, context: Optional[ArithmeticContext]) raises thin -> Float,
    ball: def(BV, /, *, context: Optional[BallContext]) raises thin -> Ball,
](values: V, context: _ContextOf[V.Element]) raises -> _UnaryResult[V]:
    comptime T = V.Element
    comptime if T == Ball:
        return rebind_var[_UnaryResult[V]](_map1[ball](values, rebind[Optional[BallContext]](context)))
    else:
        comptime assert _Real[T], "This function takes Integer, Rational, Float or Ball elements."
        return rebind_var[_UnaryResult[V]](_map1[real](values, rebind[Optional[ArithmeticContext]](context)))


def _real_unary_pair[
    V: _UnaryBatch, RV: ImplicitlyCopyable & Deinitable, BV: ImplicitlyCopyable & Deinitable, //,
    real: def(RV, /, *, context: Optional[ArithmeticContext]) raises thin -> Tuple[Float, Float],
    ball: def(BV, /, *, context: Optional[BallContext]) raises thin -> Tuple[Ball, Ball],
](values: V, context: _ContextOf[V.Element]) raises -> Tuple[_UnaryResult[V], _UnaryResult[V]]:
    comptime T = V.Element
    comptime Pair = Tuple[_UnaryResult[V], _UnaryResult[V]]
    comptime if T == Ball:
        return rebind_var[Pair](_map1_pair[ball](values, rebind[Optional[BallContext]](context)))
    else:
        comptime assert _Real[T], "This function takes Integer, Rational, Float or Ball elements."
        return rebind_var[Pair](_map1_pair[real](values, rebind[Optional[ArithmeticContext]](context)))


def _binary[
    A: _MathInput & ImplicitlyCopyable & Deinitable, B: _MathInput & ImplicitlyCopyable & Deinitable,
    RV: ImplicitlyCopyable & Deinitable, RW: ImplicitlyCopyable & Deinitable,
    BV: ImplicitlyCopyable & Deinitable, BW: ImplicitlyCopyable & Deinitable,
    CV: ImplicitlyCopyable & Deinitable, CW: ImplicitlyCopyable & Deinitable,
    KV: ImplicitlyCopyable & Deinitable, KW: ImplicitlyCopyable & Deinitable, //,
    real: def(RV, RW, /, *, context: Optional[ArithmeticContext]) raises thin -> Float,
    ball: def(BV, BW, /, *, context: Optional[BallContext]) raises thin -> Ball,
    complex: def(CV, CW, /, *, context: _ComplexContextArgument) raises thin -> Complex,
    complex_ball: def(KV, KW, /, *, context: Optional[BallContext]) raises thin -> ComplexBall,
](a: A, b: B, context: _ContextOf[_Pair[A, B]]) raises -> _Result[_Pair[A, B], A, B]:
    comptime if _Pair[A, B] == ComplexBall:
        return rebind_var[_Result[_Pair[A, B], A, B]](_map2[complex_ball](a, b, rebind[Optional[BallContext]](context)))
    elif _Pair[A, B] == Complex:
        return rebind_var[_Result[_Pair[A, B], A, B]](_map2[complex](a, b, rebind[_ComplexContextArgument](context)))
    else:
        return _real_binary[real, ball](a, b, context)


def _real_binary[
    A: _MathInput & ImplicitlyCopyable & Deinitable, B: _MathInput & ImplicitlyCopyable & Deinitable,
    RV: ImplicitlyCopyable & Deinitable, RW: ImplicitlyCopyable & Deinitable,
    BV: ImplicitlyCopyable & Deinitable, BW: ImplicitlyCopyable & Deinitable, //,
    real: def(RV, RW, /, *, context: Optional[ArithmeticContext]) raises thin -> Float,
    ball: def(BV, BW, /, *, context: Optional[BallContext]) raises thin -> Ball,
](a: A, b: B, context: _ContextOf[_Pair[A, B]]) raises -> _Result[_Pair[A, B], A, B]:
    comptime if _Pair[A, B] == Ball:
        return rebind_var[_Result[_Pair[A, B], A, B]](_map2[ball](a, b, rebind[Optional[BallContext]](context)))
    else:
        comptime assert _Pair[A, B] == Float, "This function takes Integer, Rational, Float or Ball values."
        return rebind_var[_Result[_Pair[A, B], A, B]](_map2[real](a, b, rebind[Optional[ArithmeticContext]](context)))


def _real_ternary[
    A: _MathInput & ImplicitlyCopyable & Deinitable, B: _MathInput & ImplicitlyCopyable & Deinitable,
    D: _MathInput & ImplicitlyCopyable & Deinitable,
    RU: ImplicitlyCopyable & Deinitable, RV: ImplicitlyCopyable & Deinitable, RW: ImplicitlyCopyable & Deinitable,
    BU: ImplicitlyCopyable & Deinitable, BV: ImplicitlyCopyable & Deinitable, BW: ImplicitlyCopyable & Deinitable, //,
    real: def(RU, RV, RW, /, *, context: Optional[ArithmeticContext]) raises thin -> Float,
    ball: def(BU, BV, BW, /, *, context: Optional[BallContext]) raises thin -> Ball,
](a: A, b: B, d: D, context: _ContextOf[_Triple[A, B, D]]) raises -> _Result[_Triple[A, B, D], A, B, D]:
    comptime F = _Triple[A, B, D]
    comptime if F == Ball:
        return rebind_var[_Result[F, A, B, D]](_map3[ball](a, b, d, rebind[Optional[BallContext]](context)))
    else:
        comptime assert F == Float, "This function takes Integer, Rational, Float or Ball values."
        return rebind_var[_Result[F, A, B, D]](_map3[real](a, b, d, rebind[Optional[ArithmeticContext]](context)))


def _real_quaternary[
    A: _MathInput & ImplicitlyCopyable & Deinitable, B: _MathInput & ImplicitlyCopyable & Deinitable,
    D: _MathInput & ImplicitlyCopyable & Deinitable, E: _MathInput & ImplicitlyCopyable & Deinitable,
    RU: ImplicitlyCopyable & Deinitable, RV: ImplicitlyCopyable & Deinitable, RW: ImplicitlyCopyable & Deinitable,
    RX: ImplicitlyCopyable & Deinitable, BU: ImplicitlyCopyable & Deinitable, BV: ImplicitlyCopyable & Deinitable,
    BW: ImplicitlyCopyable & Deinitable, BX: ImplicitlyCopyable & Deinitable, //,
    real: def(RU, RV, RW, RX, /, *, context: Optional[ArithmeticContext]) raises thin -> Float,
    ball: def(BU, BV, BW, BX, /, *, context: Optional[BallContext]) raises thin -> Ball,
](a: A, b: B, d: D, e: E, context: _ContextOf[_Quadruple[A, B, D, E]]) raises -> _Result[_Quadruple[A, B, D, E], A, B, D, E]:
    comptime F = _Quadruple[A, B, D, E]
    comptime if F == Ball:
        return rebind_var[_Result[F, A, B, D, E]](_map4[ball](a, b, d, e, rebind[Optional[BallContext]](context)))
    else:
        comptime assert F == Float, "This function takes Integer, Rational, Float or Ball values."
        return rebind_var[_Result[F, A, B, D, E]](_map4[real](a, b, d, e, rebind[Optional[ArithmeticContext]](context)))


comptime _ADD = 0
comptime _SUBTRACT = 1
comptime _MULTIPLY = 2
comptime _DIVIDE = 3


def _operator[
    operation: Int, R: ImplicitlyCopyable & Deinitable,
    A: _MapArgument & ImplicitlyCopyable & Deinitable, B: _MapArgument & ImplicitlyCopyable & Deinitable,
](a: A, b: B) raises -> Batch[R]:
    """A batch operator, which applies the scalar arithmetic on the batch
    executor, several times faster than mapping the scalar function."""
    comptime assert _Batched[A] or _Batched[B], (
        "apn_mojo.batch functions need a batch argument; use the apn_mojo function of the same name for scalars."
    )
    # The generic operators take numbers; an integer literal of any width becomes an Integer first.
    comptime if conforms_to(A, _WholeLiteral):
        return _operator[operation, R](a._exact(), b)
    elif conforms_to(B, _WholeLiteral):
        return _operator[operation, R](a, b._exact())
    comptime if _Batched[A]:
        ref x = rebind[Batch[_ElementOf[A]]](a)
        comptime if operation == _ADD:
            return rebind_var[Batch[R]](x + b)
        elif operation == _SUBTRACT:
            return rebind_var[Batch[R]](x - b)
        elif operation == _MULTIPLY:
            return rebind_var[Batch[R]](x * b)
        else:
            return rebind_var[Batch[R]](x / b)
    else:
        ref y = rebind[Batch[_ElementOf[B]]](b)
        comptime if operation == _ADD:
            return rebind_var[Batch[R]](y.__radd__(a))
        elif operation == _SUBTRACT:
            return rebind_var[Batch[R]](y.__rsub__(a))
        elif operation == _MULTIPLY:
            return rebind_var[Batch[R]](y.__rmul__(a))
        else:
            return rebind_var[Batch[R]](y.__rtruediv__(a))


def _arithmetic[
    A: _MathInput & ImplicitlyCopyable & Deinitable, B: _MathInput & ImplicitlyCopyable & Deinitable,
    RV: ImplicitlyCopyable & Deinitable, RW: ImplicitlyCopyable & Deinitable,
    CV: ImplicitlyCopyable & Deinitable, CW: ImplicitlyCopyable & Deinitable,
    BV: ImplicitlyCopyable & Deinitable, BW: ImplicitlyCopyable & Deinitable,
    KV: ImplicitlyCopyable & Deinitable, KW: ImplicitlyCopyable & Deinitable, //,
    I: _BatchElement & ImplicitlyCopyable & Deinitable, operation: Int,
    integer: def(Integer, Integer) raises thin -> I,
    rational: def(Rational, Rational) raises thin -> Rational,
    real: def(RV, RW, /, *, context: Optional[ArithmeticContext]) raises thin -> Float,
    complex: def(CV, CW, /, *, context: _ComplexContextArgument) raises thin -> Complex,
    ball: def(BV, BW, /, *, context: Optional[BallContext]) raises thin -> Ball,
    complex_ball: def(KV, KW, /, *, context: Optional[BallContext]) raises thin -> ComplexBall,
](a: A, b: B) raises -> _Result[_Arithmetic[A, B, I], A, B]:
    """Keep dense operators for non-ball operands and map scalar kernels otherwise."""
    comptime R = _Arithmetic[A, B, I]
    comptime Output = _Result[R, A, B]
    comptime if not (_Sparse[A] or _Sparse[B] or _Balls[R]):
        return rebind_var[Output](_operator[operation, R](_dense(a), _dense(b)))
    elif _FamilyOf[A] == Integer and _FamilyOf[B] == Integer:
        # Integer division returns Rational but still takes two Integers.
        return rebind_var[Output](_map2[_no_context[integer]](a, b, _ComplexContextArgument()))
    elif R == Rational:
        return rebind_var[Output](_map2[_no_context[rational]](a, b, _ComplexContextArgument()))
    elif R == ComplexBall:
        return rebind_var[Output](_map2[complex_ball](a, b, Optional[BallContext]()))
    elif R == Ball:
        return rebind_var[Output](_map2[ball](a, b, Optional[BallContext]()))
    elif R == Complex:
        return rebind_var[Output](_map2[complex](a, b, _ComplexContextArgument()))
    else:
        return rebind_var[Output](_map2[real](a, b, Optional[ArithmeticContext]()))


def _rounded_arithmetic[
    A: _MathInput & ImplicitlyCopyable & Deinitable, B: _MathInput & ImplicitlyCopyable & Deinitable,
    C: ImplicitlyCopyable, RV: ImplicitlyCopyable & Deinitable, RW: ImplicitlyCopyable & Deinitable,
    CV: ImplicitlyCopyable & Deinitable, CW: ImplicitlyCopyable & Deinitable,
    BV: ImplicitlyCopyable & Deinitable, BW: ImplicitlyCopyable & Deinitable,
    KV: ImplicitlyCopyable & Deinitable, KW: ImplicitlyCopyable & Deinitable, //,
    real: def(RV, RW, /, *, context: Optional[ArithmeticContext]) raises thin -> Float,
    complex: def(CV, CW, /, *, context: _ComplexContextArgument) raises thin -> Complex,
    ball: def(BV, BW, /, *, context: Optional[BallContext]) raises thin -> Ball,
    complex_ball: def(KV, KW, /, *, context: Optional[BallContext]) raises thin -> ComplexBall,
](a: A, b: B, context: C) raises -> _Result[_WithContext[_Arithmetic[A, B, Integer], C], A, B]:
    """Arithmetic rounded with the context's family: Float, Complex or a ball."""
    comptime F = _Arithmetic[A, B, Integer]
    comptime R = _WithContext[F, C]
    comptime assert not _Balls[F] or _BallContextType[C], "Ball values take a BallContext."
    comptime if R == ComplexBall:
        return rebind_var[_Result[R, A, B]](_map2[complex_ball](a, b, _ball_context(context)))
    elif R == Ball:
        return rebind_var[_Result[R, A, B]](_map2[ball](a, b, _ball_context(context)))
    elif R == Complex:
        return rebind_var[_Result[R, A, B]](_map2[complex](a, b, _complex_reduction_context(context)))
    else:
        return rebind_var[_Result[R, A, B]](_map2[real](a, b, _uniform_reduction_context(context)))


def _ordered[
    A: _MathInput & ImplicitlyCopyable & Deinitable, B: _MathInput & ImplicitlyCopyable & Deinitable,
    RV: ImplicitlyCopyable & Deinitable, RW: ImplicitlyCopyable & Deinitable,
    BV: ImplicitlyCopyable & Deinitable, BW: ImplicitlyCopyable & Deinitable, //,
    integer: def(Integer, Integer) raises thin -> Integer,
    rational: def(Rational, Rational) raises thin -> Rational,
    real: def(RV, RW, /, *, context: Optional[ArithmeticContext]) raises thin -> Float,
    ball: def(BV, BW, /, *, context: Optional[BallContext]) raises thin -> Ball,
](a: A, b: B) raises -> _Result[_Arithmetic[A, B, Integer], A, B]:
    """maximum and minimum: exact without a context; real families only."""
    comptime R = _Arithmetic[A, B, Integer]
    comptime assert R != Complex and R != ComplexBall, "Complex numbers have no order."
    comptime if R == Integer:
        return rebind_var[_Result[R, A, B]](_map2[_no_context[integer]](a, b, _ComplexContextArgument()))
    elif R == Rational:
        return rebind_var[_Result[R, A, B]](_map2[_no_context[rational]](a, b, _ComplexContextArgument()))
    elif R == Ball:
        return rebind_var[_Result[R, A, B]](_map2[ball](a, b, Optional[BallContext]()))
    else:
        return rebind_var[_Result[R, A, B]](_map2[real](a, b, Optional[ArithmeticContext]()))


def _ordered_with[
    A: _MathInput & ImplicitlyCopyable & Deinitable, B: _MathInput & ImplicitlyCopyable & Deinitable,
    C: ImplicitlyCopyable, RV: ImplicitlyCopyable & Deinitable, RW: ImplicitlyCopyable & Deinitable,
    BV: ImplicitlyCopyable & Deinitable, BW: ImplicitlyCopyable & Deinitable, //,
    real: def(RV, RW, /, *, context: Optional[ArithmeticContext]) raises thin -> Float,
    ball: def(BV, BW, /, *, context: Optional[BallContext]) raises thin -> Ball,
](a: A, b: B, context: C) raises -> _Result[_WithContext[_Arithmetic[A, B, Integer], C], A, B]:
    comptime F = _Arithmetic[A, B, Integer]
    comptime R = _WithContext[F, C]
    comptime assert R == Float or R == Ball, "maximum, minimum and clip take real values with an ArithmeticContext or a BallContext."
    comptime assert not _Balls[F] or _BallContextType[C], "Ball values take a BallContext."
    comptime if R == Ball:
        return rebind_var[_Result[R, A, B]](_map2[ball](a, b, _ball_context(context)))
    else:
        return rebind_var[_Result[R, A, B]](_map2[real](a, b, _uniform_reduction_context(context)))


def _lift_reciprocal[V: _UnaryBatch, //](value: V) raises -> _Stored[V, Rational if V.Element == Integer else V.Element]:
    comptime T = V.Element
    comptime R = Rational if T == Integer else T
    comptime if T == Integer:
        return rebind_var[_Stored[V, R]](_map1[_bare1[_integer_reciprocal]](value, _ComplexContextArgument()))
    elif T == Rational:
        return rebind_var[_Stored[V, R]](_map1[_bare1[_rational_reciprocal]](value, _ComplexContextArgument()))
    elif T == Float:
        return rebind_var[_Stored[V, R]](_map1[_float_reciprocal](value, Optional[ArithmeticContext]()))
    elif T == Complex:
        return rebind_var[_Stored[V, R]](_map1[_complex_reciprocal](value, _ComplexContextArgument()))
    elif T == Ball:
        return rebind_var[_Stored[V, R]](_map1[_ball_reciprocal](value, Optional[BallContext]()))
    else:
        comptime assert T == ComplexBall, "reciprocal takes Integer, Rational, Float, Complex or ball elements."
        return rebind_var[_Stored[V, R]](_map1[_complex_ball_reciprocal](value, Optional[BallContext]()))


def _lift_reciprocal[V: _UnaryBatch, C: ImplicitlyCopyable, //](value: V, *, context: C) raises -> _Stored[V, _WithContext[V.Element, C]]:
    comptime T = V.Element
    comptime R = _WithContext[T, C]
    comptime assert not _Balls[T] or _BallContextType[C], "Ball values take a BallContext."
    comptime if R == ComplexBall:
        return rebind_var[_Stored[V, R]](_map1[_complex_ball_reciprocal](value, _ball_context(context)))
    elif R == Ball:
        return rebind_var[_Stored[V, R]](_map1[_ball_reciprocal](value, _ball_context(context)))
    elif R == Complex:
        return rebind_var[_Stored[V, R]](_map1[_complex_reciprocal](value, _complex_reduction_context(context)))
    else:
        return rebind_var[_Stored[V, R]](_map1[_float_reciprocal](value, _uniform_reduction_context(context)))


comptime _Clipped[
    A: ImplicitlyCopyable & Deinitable, B: ImplicitlyCopyable & Deinitable, D: ImplicitlyCopyable & Deinitable,
] = _ExactPair[_Arithmetic[A, B, Integer], _FamilyOf[D], Integer]


def _lift_clip[A: _MathInput & ImplicitlyCopyable & Deinitable, B: _MathInput & ImplicitlyCopyable & Deinitable, D: _MathInput & ImplicitlyCopyable & Deinitable, //](value: A, a_min: B, a_max: D) raises -> _Result[_Clipped[A, B, D], A, B, D]:
    comptime R = _Clipped[A, B, D]
    comptime assert R != Complex and R != ComplexBall, "Complex numbers have no order."
    comptime if R == Integer:
        return rebind_var[_Result[R, A, B, D]](_map3[_bare3[_integer_clip]](value, a_min, a_max, _ComplexContextArgument()))
    elif R == Rational:
        return rebind_var[_Result[R, A, B, D]](_map3[_bare3[_rational_clip]](value, a_min, a_max, _ComplexContextArgument()))
    elif R == Ball:
        return rebind_var[_Result[R, A, B, D]](_map3[_ball_clip](value, a_min, a_max, Optional[BallContext]()))
    else:
        return rebind_var[_Result[R, A, B, D]](_map3[_float_clip](value, a_min, a_max, Optional[ArithmeticContext]()))


def _lift_clip[A: _MathInput & ImplicitlyCopyable & Deinitable, B: _MathInput & ImplicitlyCopyable & Deinitable, D: _MathInput & ImplicitlyCopyable & Deinitable, C: ImplicitlyCopyable, //](value: A, a_min: B, a_max: D, *, context: C) raises -> _Result[_WithContext[_Clipped[A, B, D], C], A, B, D]:
    comptime F = _Clipped[A, B, D]
    comptime R = _WithContext[F, C]
    comptime assert R == Float or R == Ball, "clip takes real values with an ArithmeticContext or a BallContext."
    comptime assert not _Balls[F] or _BallContextType[C], "Ball values take a BallContext."
    comptime if R == Ball:
        return rebind_var[_Result[R, A, B, D]](_map3[_ball_clip](value, a_min, a_max, _ball_context(context)))
    else:
        return rebind_var[_Result[R, A, B, D]](_map3[_float_clip](value, a_min, a_max, _uniform_reduction_context(context)))


def _lift_abs[V: _UnaryBatch, //](value: V, *, context: _MagnitudeContext[V.Element] = _MagnitudeContext[V.Element]()) raises -> _Stored[V, _Magnitude[V.Element]]:
    comptime T = V.Element
    comptime R = _Magnitude[T]
    comptime if T == Integer:
        return rebind_var[_Stored[V, R]](_map1[_bare1[_integer_abs]](value, _ComplexContextArgument()))
    elif T == Rational:
        return rebind_var[_Stored[V, R]](_map1[_bare1[_rational_abs]](value, _ComplexContextArgument()))
    elif T == Float:
        return rebind_var[_Stored[V, R]](_map1[_bare1[_float_abs]](value, _ComplexContextArgument()))
    elif T == Complex:
        return rebind_var[_Stored[V, R]](_map1[_complex_abs](value, rebind[Optional[ArithmeticContext]](context)))
    elif T == Ball:
        return rebind_var[_Stored[V, R]](_map1[_ball_abs](value, rebind[Optional[BallContext]](context)))
    else:
        comptime assert T == ComplexBall, "abs takes Integer, Rational, Float, Complex or ball elements."
        return rebind_var[_Stored[V, R]](_map1[_complex_ball_abs](value, rebind[Optional[BallContext]](context)))


def _integral[
    V: _UnaryBatch, //,
    integer: def(Integer) raises thin -> Integer,
    rational: def(Rational) raises thin -> Integer,
    real: def(Float) raises thin -> Integer,
](values: V) raises -> _Stored[V, Integer]:
    comptime T = V.Element
    comptime if T == Integer:
        return _map1[_bare1[integer]](values, _ComplexContextArgument())
    elif T == Rational:
        return _map1[_bare1[rational]](values, _ComplexContextArgument())
    else:
        comptime assert T == Float, "This function takes Integer, Rational or Float elements."
        return _map1[_bare1[real]](values, _ComplexContextArgument())


def _lift_conjugate[V: _UnaryBatch, //](value: V) raises -> _Stored[V, V.Element]:
    comptime T = V.Element
    comptime if T == Complex:
        return rebind_var[_Stored[V, T]](_map1[_bare1[_complex_conjugate]](value, _ComplexContextArgument()))
    else:
        comptime assert T == ComplexBall, "conjugate takes Complex or ComplexBall elements."
        return rebind_var[_Stored[V, T]](_map1[_bare1[_complex_ball_conjugate]](value, _ComplexContextArgument()))


def _lift_real[V: _UnaryBatch, //](value: V) raises -> _Stored[V, _Magnitude[V.Element]]:
    comptime T = V.Element
    comptime if T == Complex:
        return rebind_var[_Stored[V, _Magnitude[T]]](_map1[_bare1[_complex_real]](value, _ComplexContextArgument()))
    else:
        comptime assert T == ComplexBall, "real takes Complex or ComplexBall elements."
        return rebind_var[_Stored[V, _Magnitude[T]]](_map1[_bare1[_complex_ball_real]](value, _ComplexContextArgument()))


def _lift_imag[V: _UnaryBatch, //](value: V) raises -> _Stored[V, _Magnitude[V.Element]]:
    comptime T = V.Element
    comptime if T == Complex:
        return rebind_var[_Stored[V, _Magnitude[T]]](_map1[_bare1[_complex_imag]](value, _ComplexContextArgument()))
    else:
        comptime assert T == ComplexBall, "imag takes Complex or ComplexBall elements."
        return rebind_var[_Stored[V, _Magnitude[T]]](_map1[_bare1[_complex_ball_imag]](value, _ComplexContextArgument()))


def _lift_angle[V: _UnaryBatch, //](value: V, *, context: _MagnitudeContext[V.Element] = _MagnitudeContext[V.Element]()) raises -> _Stored[V, _Magnitude[V.Element]]:
    comptime T = V.Element
    comptime if T == Complex:
        return rebind_var[_Stored[V, _Magnitude[T]]](_map1[_complex_angle](value, rebind[Optional[ArithmeticContext]](context)))
    else:
        comptime assert T == ComplexBall, "angle takes Complex or ComplexBall elements."
        return rebind_var[_Stored[V, _Magnitude[T]]](_map1[_complex_ball_angle](value, rebind[Optional[BallContext]](context)))


def _float_root(value: _FloatArgument, n: Integer, /, *, context: Optional[ArithmeticContext]) raises -> Float:
    return _float_rootn(value, Int(n), context=context)


def _ball_root(value: _BallArgument, n: Integer, /, *, context: Optional[BallContext]) raises -> Ball:
    return _ball_rootn(value, Int(n), context=context)


def _lift_rootn[V: _UnaryBatch, //](value: V, n: Int, *, context: _ContextOf[V.Element] = _ContextOf[V.Element]()) raises -> _Stored[V, _Mapped[V.Element]]:
    comptime T = V.Element
    comptime R = _Mapped[T]
    var result = _real_binary[_float_root, _ball_root](value, Integer(n), rebind[_ContextOf[_Pair[V, Integer]]](context))
    return rebind_var[_Stored[V, R]](result^)


def _float_branch(value: _FloatArgument, k: Integer, /, *, context: Optional[ArithmeticContext]) raises -> Float:
    return _float_lambertw(value, k=Int(k), context=context)


def _ball_branch(value: _BallArgument, k: Integer, /, *, context: Optional[BallContext]) raises -> Ball:
    return _ball_lambertw(value, k=Int(k), context=context)


def _lift_lambertw[V: _UnaryBatch, //](value: V, *, k: Int = 0, context: _ContextOf[V.Element] = _ContextOf[V.Element]()) raises -> _Stored[V, _Mapped[V.Element]]:
    comptime T = V.Element
    var result = _real_binary[_float_branch, _ball_branch](
        value, Integer(k), rebind[_ContextOf[_Pair[V, Integer]]](context)
    )
    return rebind_var[_Stored[V, _Mapped[T]]](result^)


def _lift_comb[A: _MathInput & ImplicitlyCopyable & Deinitable, B: _MathInput & ImplicitlyCopyable & Deinitable, //](N: A, k: B, *, repetition: Bool = False) raises -> _Result[Integer, A, B]:
    if repetition:
        return _map2[_no_context[_comb_repeated]](N, k, _ComplexContextArgument())
    return _map2[_no_context[_integer_comb]](N, k, _ComplexContextArgument())


# ---------------------------------------------------------------- selection


comptime _Chosen[A: ImplicitlyCopyable & Deinitable, B: ImplicitlyCopyable & Deinitable] = (
    _ElementOf[A] if _Batched[A] else _ElementOf[B]
)


def _select[E: ImplicitlyCopyable & Deinitable](condition: Bool, a: E, b: E, /) raises -> E:
    return a if condition else b


def where[A: _MapArgument & ImplicitlyCopyable & Deinitable, B: _MapArgument & ImplicitlyCopyable & Deinitable, //](
    condition: Mask, a: A, b: B,
) raises -> Batch[_Chosen[A, B]]:
    """Elements of `a` where `condition` holds and of `b` elsewhere, like `numpy.where`.

    `a` and `b` broadcast to the mask's shape; masks do not broadcast. A
    scalar converts exactly to the batch's family, as `vmap` converts it.

    Parameters:
        A: The type of `a`, inferred.
        B: The type of `b`, inferred.

    Args:
        condition: The mask.
        a: A batch or a scalar.
        b: A batch or a scalar; at least one of `a` and `b` is a batch.

    Returns:
        A batch of the mask's shape.

    Raises:
        When `a` or `b` does not broadcast to the mask's shape.

    Examples:
        ```mojo
        from apn_mojo import Batch, Integer, batch

        var xs = Batch[Integer]([-2, 3, -1, 5])
        print(batch.where(xs > 0, xs, Integer(0)))  # => [0, 3, 0, 5]
        ```
    """
    comptime assert _Batched[A] or _Batched[B], "where needs a batch for a or b."
    comptime if _Batched[A] and _Batched[B]:
        comptime assert _ElementOf[A] == _ElementOf[B], "where takes batches of one family; convert one first."
    var plan = _BroadcastPlan(condition.shape())
    var mask = condition if len(plan.shape) else Mask(condition.to_list(), shape=[1])
    var result = vmap[_select[_Chosen[A, B]]](in_axes=_map_levels(plan, [True, _Batched[A], _Batched[B]]))(
        mask, _mapped_operand(a, plan), _mapped_operand(b, plan),
    )
    return _mapped_result(plan, rebind_var[Batch[_Chosen[A, B]]](result^))


# Generated by scripts/math_api/generate.py. Edit docstrings here and signatures in the catalog.


@always_inline
def _bound2[
    T: ImplicitlyCopyable & Deinitable, A: _MathInput & ImplicitlyCopyable & Deinitable, B: _MathInput & ImplicitlyCopyable & Deinitable,
    V: ImplicitlyCopyable & Deinitable, W: ImplicitlyCopyable & Deinitable, C: ImplicitlyCopyable & Deinitable, R: _BatchElement & ImplicitlyCopyable & Deinitable,
    function: def(V, W, /, *, context: C) raises thin -> R,
](element: T, /, *, context: Tuple[A, B, C]) raises -> R:
    return function(_operand[V, 0](element, context), _operand[W, 1](element, context), context=context[2])


def _map2[
    V: ImplicitlyCopyable & Deinitable, W: ImplicitlyCopyable & Deinitable,
    C: ImplicitlyCopyable & Deinitable & Defaultable, R: _BatchElement & ImplicitlyCopyable & Deinitable,
    A: _MathInput & ImplicitlyCopyable & Deinitable, B: _MathInput & ImplicitlyCopyable & Deinitable, //,
    function: def(V, W, /, *, context: C) raises thin -> R,
](a: A, b: B, context: C) raises -> _Result[R, A, B] where _Context[C]:
    comptime Output = _Result[R, A, B]
    comptime if _sparse_count[2, A, B]() > 1:
        var plan = _align((a, b))
        return rebind_var[Output](_map_aligned[_bound2[type_of(plan).Row, A, B, V, W, C, R, function]](
            plan^, (a, b, context),
        ))
    elif _Sparse[A]:
        comptime T = downcast[_FamilyOf[A], _BatchElement & ImplicitlyCopyable & Deinitable]
        ref source = rebind[SparseBatch[T]](a)
        return rebind_var[Output](_map_numeric[T, T, Tuple[A, B, C], R, False, _bound2[T, A, B, V, W, C, R, function]](
            source, (a, b, context),
        ))
    elif _Sparse[B]:
        comptime T = downcast[_FamilyOf[B], _BatchElement & ImplicitlyCopyable & Deinitable]
        ref source = rebind[SparseBatch[T]](b)
        return rebind_var[Output](_map_numeric[T, T, Tuple[A, B, C], R, False, _bound2[T, A, B, V, W, C, R, function]](
            source, (a, b, context),
        ))
    else:
        return rebind_var[Output](_dense2[function](_dense(a), _dense(b), context))


def _dense2[
    V: ImplicitlyCopyable & Deinitable, W: ImplicitlyCopyable & Deinitable,
    C: ImplicitlyCopyable & Deinitable & Defaultable, R: ImplicitlyCopyable & Deinitable,
    A: _MapArgument & ImplicitlyCopyable & Deinitable, B: _MapArgument & ImplicitlyCopyable & Deinitable, //,
    function: def(V, W, /, *, context: C) raises thin -> R,
](a: A, b: B, context: C) raises -> Batch[R] where _Context[C]:
    comptime assert _Batched[A] or _Batched[B], (
        "apn_mojo.batch functions need a batch argument; use the apn_mojo function of the same name for scalars."
    )
    var plan = _plan_pair(a, b)
    var result = vmap[function](in_axes=_map_levels(plan, [_Batched[A], _Batched[B]]))(
        _mapped_operand(a, plan), _mapped_operand(b, plan), context=context,
    )
    return _mapped_result(plan, rebind_var[Batch[R]](result^))


@always_inline
def _bound3[
    T: ImplicitlyCopyable & Deinitable, A: _MathInput & ImplicitlyCopyable & Deinitable, B: _MathInput & ImplicitlyCopyable & Deinitable, D: _MathInput & ImplicitlyCopyable & Deinitable,
    V: ImplicitlyCopyable & Deinitable, W: ImplicitlyCopyable & Deinitable, X: ImplicitlyCopyable & Deinitable, C: ImplicitlyCopyable & Deinitable, R: _BatchElement & ImplicitlyCopyable & Deinitable,
    function: def(V, W, X, /, *, context: C) raises thin -> R,
](element: T, /, *, context: Tuple[A, B, D, C]) raises -> R:
    return function(_operand[V, 0](element, context), _operand[W, 1](element, context), _operand[X, 2](element, context), context=context[3])


def _map3[
    V: ImplicitlyCopyable & Deinitable, W: ImplicitlyCopyable & Deinitable, X: ImplicitlyCopyable & Deinitable,
    C: ImplicitlyCopyable & Deinitable & Defaultable, R: _BatchElement & ImplicitlyCopyable & Deinitable,
    A: _MathInput & ImplicitlyCopyable & Deinitable, B: _MathInput & ImplicitlyCopyable & Deinitable, D: _MathInput & ImplicitlyCopyable & Deinitable, //,
    function: def(V, W, X, /, *, context: C) raises thin -> R,
](a: A, b: B, d: D, context: C) raises -> _Result[R, A, B, D] where _Context[C]:
    comptime Output = _Result[R, A, B, D]
    comptime if _sparse_count[3, A, B, D]() > 1:
        var plan = _align((a, b, d))
        return rebind_var[Output](_map_aligned[_bound3[type_of(plan).Row, A, B, D, V, W, X, C, R, function]](
            plan^, (a, b, d, context),
        ))
    elif _Sparse[A]:
        comptime T = downcast[_FamilyOf[A], _BatchElement & ImplicitlyCopyable & Deinitable]
        ref source = rebind[SparseBatch[T]](a)
        return rebind_var[Output](_map_numeric[T, T, Tuple[A, B, D, C], R, False, _bound3[T, A, B, D, V, W, X, C, R, function]](
            source, (a, b, d, context),
        ))
    elif _Sparse[B]:
        comptime T = downcast[_FamilyOf[B], _BatchElement & ImplicitlyCopyable & Deinitable]
        ref source = rebind[SparseBatch[T]](b)
        return rebind_var[Output](_map_numeric[T, T, Tuple[A, B, D, C], R, False, _bound3[T, A, B, D, V, W, X, C, R, function]](
            source, (a, b, d, context),
        ))
    elif _Sparse[D]:
        comptime T = downcast[_FamilyOf[D], _BatchElement & ImplicitlyCopyable & Deinitable]
        ref source = rebind[SparseBatch[T]](d)
        return rebind_var[Output](_map_numeric[T, T, Tuple[A, B, D, C], R, False, _bound3[T, A, B, D, V, W, X, C, R, function]](
            source, (a, b, d, context),
        ))
    else:
        return rebind_var[Output](_dense3[function](_dense(a), _dense(b), _dense(d), context))


def _dense3[
    V: ImplicitlyCopyable & Deinitable, W: ImplicitlyCopyable & Deinitable, X: ImplicitlyCopyable & Deinitable,
    C: ImplicitlyCopyable & Deinitable & Defaultable, R: ImplicitlyCopyable & Deinitable,
    A: _MapArgument & ImplicitlyCopyable & Deinitable, B: _MapArgument & ImplicitlyCopyable & Deinitable, D: _MapArgument & ImplicitlyCopyable & Deinitable, //,
    function: def(V, W, X, /, *, context: C) raises thin -> R,
](a: A, b: B, d: D, context: C) raises -> Batch[R] where _Context[C]:
    comptime assert _Batched[A] or _Batched[B] or _Batched[D], (
        "apn_mojo.batch functions need a batch argument; use the apn_mojo function of the same name for scalars."
    )
    var plan = _BroadcastPlan(_BroadcastPlan.merge(_shape_of(a), _shape_of(b)), _shape_of(d))
    var result = vmap[function](in_axes=_map_levels(plan, [_Batched[A], _Batched[B], _Batched[D]]))(
        _mapped_operand(a, plan), _mapped_operand(b, plan), _mapped_operand(d, plan), context=context,
    )
    return _mapped_result(plan, rebind_var[Batch[R]](result^))


@always_inline
def _bound4[
    T: ImplicitlyCopyable & Deinitable, A: _MathInput & ImplicitlyCopyable & Deinitable, B: _MathInput & ImplicitlyCopyable & Deinitable, D: _MathInput & ImplicitlyCopyable & Deinitable, E: _MathInput & ImplicitlyCopyable & Deinitable,
    V: ImplicitlyCopyable & Deinitable, W: ImplicitlyCopyable & Deinitable, X: ImplicitlyCopyable & Deinitable, Y: ImplicitlyCopyable & Deinitable, C: ImplicitlyCopyable & Deinitable, R: _BatchElement & ImplicitlyCopyable & Deinitable,
    function: def(V, W, X, Y, /, *, context: C) raises thin -> R,
](element: T, /, *, context: Tuple[A, B, D, E, C]) raises -> R:
    return function(_operand[V, 0](element, context), _operand[W, 1](element, context), _operand[X, 2](element, context), _operand[Y, 3](element, context), context=context[4])


def _map4[
    V: ImplicitlyCopyable & Deinitable, W: ImplicitlyCopyable & Deinitable, X: ImplicitlyCopyable & Deinitable, Y: ImplicitlyCopyable & Deinitable,
    C: ImplicitlyCopyable & Deinitable & Defaultable, R: _BatchElement & ImplicitlyCopyable & Deinitable,
    A: _MathInput & ImplicitlyCopyable & Deinitable, B: _MathInput & ImplicitlyCopyable & Deinitable, D: _MathInput & ImplicitlyCopyable & Deinitable, E: _MathInput & ImplicitlyCopyable & Deinitable, //,
    function: def(V, W, X, Y, /, *, context: C) raises thin -> R,
](a: A, b: B, d: D, e: E, context: C) raises -> _Result[R, A, B, D, E] where _Context[C]:
    comptime Output = _Result[R, A, B, D, E]
    comptime if _sparse_count[4, A, B, D, E]() > 1:
        var plan = _align((a, b, d, e))
        return rebind_var[Output](_map_aligned[_bound4[type_of(plan).Row, A, B, D, E, V, W, X, Y, C, R, function]](
            plan^, (a, b, d, e, context),
        ))
    elif _Sparse[A]:
        comptime T = downcast[_FamilyOf[A], _BatchElement & ImplicitlyCopyable & Deinitable]
        ref source = rebind[SparseBatch[T]](a)
        return rebind_var[Output](_map_numeric[T, T, Tuple[A, B, D, E, C], R, False, _bound4[T, A, B, D, E, V, W, X, Y, C, R, function]](
            source, (a, b, d, e, context),
        ))
    elif _Sparse[B]:
        comptime T = downcast[_FamilyOf[B], _BatchElement & ImplicitlyCopyable & Deinitable]
        ref source = rebind[SparseBatch[T]](b)
        return rebind_var[Output](_map_numeric[T, T, Tuple[A, B, D, E, C], R, False, _bound4[T, A, B, D, E, V, W, X, Y, C, R, function]](
            source, (a, b, d, e, context),
        ))
    elif _Sparse[D]:
        comptime T = downcast[_FamilyOf[D], _BatchElement & ImplicitlyCopyable & Deinitable]
        ref source = rebind[SparseBatch[T]](d)
        return rebind_var[Output](_map_numeric[T, T, Tuple[A, B, D, E, C], R, False, _bound4[T, A, B, D, E, V, W, X, Y, C, R, function]](
            source, (a, b, d, e, context),
        ))
    elif _Sparse[E]:
        comptime T = downcast[_FamilyOf[E], _BatchElement & ImplicitlyCopyable & Deinitable]
        ref source = rebind[SparseBatch[T]](e)
        return rebind_var[Output](_map_numeric[T, T, Tuple[A, B, D, E, C], R, False, _bound4[T, A, B, D, E, V, W, X, Y, C, R, function]](
            source, (a, b, d, e, context),
        ))
    else:
        return rebind_var[Output](_dense4[function](_dense(a), _dense(b), _dense(d), _dense(e), context))


def _dense4[
    V: ImplicitlyCopyable & Deinitable, W: ImplicitlyCopyable & Deinitable, X: ImplicitlyCopyable & Deinitable, Y: ImplicitlyCopyable & Deinitable,
    C: ImplicitlyCopyable & Deinitable & Defaultable, R: ImplicitlyCopyable & Deinitable,
    A: _MapArgument & ImplicitlyCopyable & Deinitable, B: _MapArgument & ImplicitlyCopyable & Deinitable, D: _MapArgument & ImplicitlyCopyable & Deinitable, E: _MapArgument & ImplicitlyCopyable & Deinitable, //,
    function: def(V, W, X, Y, /, *, context: C) raises thin -> R,
](a: A, b: B, d: D, e: E, context: C) raises -> Batch[R] where _Context[C]:
    comptime assert _Batched[A] or _Batched[B] or _Batched[D] or _Batched[E], (
        "apn_mojo.batch functions need a batch argument; use the apn_mojo function of the same name for scalars."
    )
    var plan = _BroadcastPlan(_BroadcastPlan.merge(_shape_of(a), _shape_of(b)), _BroadcastPlan.merge(_shape_of(d), _shape_of(e)))
    var result = vmap[function](in_axes=_map_levels(plan, [_Batched[A], _Batched[B], _Batched[D], _Batched[E]]))(
        _mapped_operand(a, plan), _mapped_operand(b, plan), _mapped_operand(d, plan), _mapped_operand(e, plan), context=context,
    )
    return _mapped_result(plan, rebind_var[Batch[R]](result^))


def sqrt[V: _UnaryBatch, //](value: V, *, context: _ContextOf[V.Element] = _ContextOf[V.Element]()) raises -> _Stored[V, _Mapped[V.Element]]:
    """The square root of every element, like `numpy.sqrt`.

    Integer, Rational and Float elements give correctly rounded Floats; Complex
    elements give principal roots; balls give enclosing balls.

    Parameters:
        V: The dense or sparse batch type, inferred.

    Args:
        value: The dense or sparse batch.
        context: The family's context, as for the scalar function; exact
            elements need one.

    Returns:
        A batch of the same shape.

    Raises:
        As the scalar function does, with the failing element's position.
    """
    return _unary[_float_sqrt, _ball_sqrt, _complex_sqrt, _complex_ball_sqrt](value, context)


def exp[V: _UnaryBatch, //](value: V, *, context: _ContextOf[V.Element] = _ContextOf[V.Element]()) raises -> _Stored[V, _Mapped[V.Element]]:
    """`apn_mojo.exp` of every element, like `numpy.exp`.

    Integer, Rational and Float elements give correctly rounded Floats; Complex
    elements give Complex numbers; balls give balls enclosing the function's
    values. The other one-argument functions follow the same rules.

    Parameters:
        V: The dense or sparse batch type, inferred.

    Args:
        value: The dense or sparse batch.
        context: The family's context, as for the scalar function; exact
            elements need one.

    Returns:
        A batch of the same shape.

    Raises:
        As the scalar function does, with the failing element's position.
    """
    return _unary[_float_exp, _ball_exp, _complex_exp, _complex_ball_exp](value, context)


def expm1[V: _UnaryBatch, //](value: V, *, context: _ContextOf[V.Element] = _ContextOf[V.Element]()) raises -> _Stored[V, _Mapped[V.Element]]:
    """`exp(x) - 1` of every real element or ball, like `numpy.expm1`.

    Parameters:
        V: The dense or sparse batch type, inferred.

    Args:
        value: The dense or sparse batch.
        context: The family's context, as for the scalar function; exact
            elements need one.

    Returns:
        A batch of the same shape.

    Raises:
        As the scalar function does, with the failing element's position.
    """
    return _real_unary[_float_expm1, _ball_expm1](value, context)


def exp2[V: _UnaryBatch, //](value: V, *, context: _ContextOf[V.Element] = _ContextOf[V.Element]()) raises -> _Stored[V, _Mapped[V.Element]]:
    """`2**x` of every real element or ball, like `numpy.exp2`.

    Parameters:
        V: The dense or sparse batch type, inferred.

    Args:
        value: The dense or sparse batch.
        context: The family's context, as for the scalar function; exact
            elements need one.

    Returns:
        A batch of the same shape.

    Raises:
        As the scalar function does, with the failing element's position.
    """
    return _real_unary[_float_exp2, _ball_exp2](value, context)


def log[V: _UnaryBatch, //](value: V, *, context: _ContextOf[V.Element] = _ContextOf[V.Element]()) raises -> _Stored[V, _Mapped[V.Element]]:
    """The natural logarithm of every element, like `numpy.log`; Complex
    elements take the principal branch.

    Parameters:
        V: The dense or sparse batch type, inferred.

    Args:
        value: The dense or sparse batch.
        context: The family's context, as for the scalar function; exact
            elements need one.

    Returns:
        A batch of the same shape.

    Raises:
        As the scalar function does, with the failing element's position.
    """
    return _unary[_float_log, _ball_log, _complex_log, _complex_ball_log](value, context)


def log1p[V: _UnaryBatch, //](value: V, *, context: _ContextOf[V.Element] = _ContextOf[V.Element]()) raises -> _Stored[V, _Mapped[V.Element]]:
    """`log(1 + x)` of every real element or ball, like `numpy.log1p`.

    Parameters:
        V: The dense or sparse batch type, inferred.

    Args:
        value: The dense or sparse batch.
        context: The family's context, as for the scalar function; exact
            elements need one.

    Returns:
        A batch of the same shape.

    Raises:
        As the scalar function does, with the failing element's position.
    """
    return _real_unary[_float_log1p, _ball_log1p](value, context)


def log2[V: _UnaryBatch, //](value: V, *, context: _ContextOf[V.Element] = _ContextOf[V.Element]()) raises -> _Stored[V, _Mapped[V.Element]]:
    """The base-2 logarithm of every real element or ball, like `numpy.log2`.

    Parameters:
        V: The dense or sparse batch type, inferred.

    Args:
        value: The dense or sparse batch.
        context: The family's context, as for the scalar function; exact
            elements need one.

    Returns:
        A batch of the same shape.

    Raises:
        As the scalar function does, with the failing element's position.
    """
    return _real_unary[_float_log2, _ball_log2](value, context)


def log10[V: _UnaryBatch, //](value: V, *, context: _ContextOf[V.Element] = _ContextOf[V.Element]()) raises -> _Stored[V, _Mapped[V.Element]]:
    """The base-10 logarithm of every real element or ball, like `numpy.log10`.

    Parameters:
        V: The dense or sparse batch type, inferred.

    Args:
        value: The dense or sparse batch.
        context: The family's context, as for the scalar function; exact
            elements need one.

    Returns:
        A batch of the same shape.

    Raises:
        As the scalar function does, with the failing element's position.
    """
    return _real_unary[_float_log10, _ball_log10](value, context)


def sin[V: _UnaryBatch, //](value: V, *, context: _ContextOf[V.Element] = _ContextOf[V.Element]()) raises -> _Stored[V, _Mapped[V.Element]]:
    """The sine of every element, like `numpy.sin`.

    Parameters:
        V: The dense or sparse batch type, inferred.

    Args:
        value: The dense or sparse batch.
        context: The family's context, as for the scalar function; exact
            elements need one.

    Returns:
        A batch of the same shape.

    Raises:
        As the scalar function does, with the failing element's position.
    """
    return _unary[_float_sin, _ball_sin, _complex_sin, _complex_ball_sin](value, context)


def cos[V: _UnaryBatch, //](value: V, *, context: _ContextOf[V.Element] = _ContextOf[V.Element]()) raises -> _Stored[V, _Mapped[V.Element]]:
    """The cosine of every element, like `numpy.cos`.

    Parameters:
        V: The dense or sparse batch type, inferred.

    Args:
        value: The dense or sparse batch.
        context: The family's context, as for the scalar function; exact
            elements need one.

    Returns:
        A batch of the same shape.

    Raises:
        As the scalar function does, with the failing element's position.
    """
    return _unary[_float_cos, _ball_cos, _complex_cos, _complex_ball_cos](value, context)


def tan[V: _UnaryBatch, //](value: V, *, context: _ContextOf[V.Element] = _ContextOf[V.Element]()) raises -> _Stored[V, _Mapped[V.Element]]:
    """The tangent of every element, like `numpy.tan`.

    Parameters:
        V: The dense or sparse batch type, inferred.

    Args:
        value: The dense or sparse batch.
        context: The family's context, as for the scalar function; exact
            elements need one.

    Returns:
        A batch of the same shape.

    Raises:
        As the scalar function does, with the failing element's position.
    """
    return _unary[_float_tan, _ball_tan, _complex_tan, _complex_ball_tan](value, context)


def sin_cos[V: _UnaryBatch, //](value: V, *, context: _ContextOf[V.Element] = _ContextOf[V.Element]()) raises -> Tuple[_Stored[V, _Mapped[V.Element]], _Stored[V, _Mapped[V.Element]]]:
    """The sines and the cosines of every real element or ball, computed together.

    Parameters:
        V: The dense or sparse batch type, inferred.

    Args:
        value: The dense or sparse batch.
        context: The family's context, as for the scalar function; exact
            elements need one.

    Returns:
        A batch of each result, both of the same shape.

    Raises:
        As the scalar function does, with the failing element's position.
    """
    return _real_unary_pair[_float_sin_cos, _ball_sin_cos](value, context)


def atan[V: _UnaryBatch, //](value: V, *, context: _ContextOf[V.Element] = _ContextOf[V.Element]()) raises -> _Stored[V, _Mapped[V.Element]]:
    """The arctangent of every element, like `numpy.arctan`.

    Parameters:
        V: The dense or sparse batch type, inferred.

    Args:
        value: The dense or sparse batch.
        context: The family's context, as for the scalar function; exact
            elements need one.

    Returns:
        A batch of the same shape.

    Raises:
        As the scalar function does, with the failing element's position.
    """
    return _unary[_float_atan, _ball_atan, _complex_atan, _complex_ball_atan](value, context)


def asin[V: _UnaryBatch, //](value: V, *, context: _ContextOf[V.Element] = _ContextOf[V.Element]()) raises -> _Stored[V, _Mapped[V.Element]]:
    """The arcsine of every element, like `numpy.arcsin`.

    Parameters:
        V: The dense or sparse batch type, inferred.

    Args:
        value: The dense or sparse batch.
        context: The family's context, as for the scalar function; exact
            elements need one.

    Returns:
        A batch of the same shape.

    Raises:
        As the scalar function does, with the failing element's position.
    """
    return _unary[_float_asin, _ball_asin, _complex_asin, _complex_ball_asin](value, context)


def acos[V: _UnaryBatch, //](value: V, *, context: _ContextOf[V.Element] = _ContextOf[V.Element]()) raises -> _Stored[V, _Mapped[V.Element]]:
    """The arccosine of every element, like `numpy.arccos`.

    Parameters:
        V: The dense or sparse batch type, inferred.

    Args:
        value: The dense or sparse batch.
        context: The family's context, as for the scalar function; exact
            elements need one.

    Returns:
        A batch of the same shape.

    Raises:
        As the scalar function does, with the failing element's position.
    """
    return _unary[_float_acos, _ball_acos, _complex_acos, _complex_ball_acos](value, context)


def sinh[V: _UnaryBatch, //](value: V, *, context: _ContextOf[V.Element] = _ContextOf[V.Element]()) raises -> _Stored[V, _Mapped[V.Element]]:
    """The hyperbolic sine of every element, like `numpy.sinh`.

    Parameters:
        V: The dense or sparse batch type, inferred.

    Args:
        value: The dense or sparse batch.
        context: The family's context, as for the scalar function; exact
            elements need one.

    Returns:
        A batch of the same shape.

    Raises:
        As the scalar function does, with the failing element's position.
    """
    return _unary[_float_sinh, _ball_sinh, _complex_sinh, _complex_ball_sinh](value, context)


def cosh[V: _UnaryBatch, //](value: V, *, context: _ContextOf[V.Element] = _ContextOf[V.Element]()) raises -> _Stored[V, _Mapped[V.Element]]:
    """The hyperbolic cosine of every element, like `numpy.cosh`.

    Parameters:
        V: The dense or sparse batch type, inferred.

    Args:
        value: The dense or sparse batch.
        context: The family's context, as for the scalar function; exact
            elements need one.

    Returns:
        A batch of the same shape.

    Raises:
        As the scalar function does, with the failing element's position.
    """
    return _unary[_float_cosh, _ball_cosh, _complex_cosh, _complex_ball_cosh](value, context)


def tanh[V: _UnaryBatch, //](value: V, *, context: _ContextOf[V.Element] = _ContextOf[V.Element]()) raises -> _Stored[V, _Mapped[V.Element]]:
    """The hyperbolic tangent of every element, like `numpy.tanh`.

    Parameters:
        V: The dense or sparse batch type, inferred.

    Args:
        value: The dense or sparse batch.
        context: The family's context, as for the scalar function; exact
            elements need one.

    Returns:
        A batch of the same shape.

    Raises:
        As the scalar function does, with the failing element's position.
    """
    return _unary[_float_tanh, _ball_tanh, _complex_tanh, _complex_ball_tanh](value, context)


def asinh[V: _UnaryBatch, //](value: V, *, context: _ContextOf[V.Element] = _ContextOf[V.Element]()) raises -> _Stored[V, _Mapped[V.Element]]:
    """The inverse hyperbolic sine of every element, like `numpy.arcsinh`.

    Parameters:
        V: The dense or sparse batch type, inferred.

    Args:
        value: The dense or sparse batch.
        context: The family's context, as for the scalar function; exact
            elements need one.

    Returns:
        A batch of the same shape.

    Raises:
        As the scalar function does, with the failing element's position.
    """
    return _unary[_float_asinh, _ball_asinh, _complex_asinh, _complex_ball_asinh](value, context)


def acosh[V: _UnaryBatch, //](value: V, *, context: _ContextOf[V.Element] = _ContextOf[V.Element]()) raises -> _Stored[V, _Mapped[V.Element]]:
    """The inverse hyperbolic cosine of every element, like `numpy.arccosh`.

    Parameters:
        V: The dense or sparse batch type, inferred.

    Args:
        value: The dense or sparse batch.
        context: The family's context, as for the scalar function; exact
            elements need one.

    Returns:
        A batch of the same shape.

    Raises:
        As the scalar function does, with the failing element's position.
    """
    return _unary[_float_acosh, _ball_acosh, _complex_acosh, _complex_ball_acosh](value, context)


def atanh[V: _UnaryBatch, //](value: V, *, context: _ContextOf[V.Element] = _ContextOf[V.Element]()) raises -> _Stored[V, _Mapped[V.Element]]:
    """The inverse hyperbolic tangent of every element, like `numpy.arctanh`.

    Parameters:
        V: The dense or sparse batch type, inferred.

    Args:
        value: The dense or sparse batch.
        context: The family's context, as for the scalar function; exact
            elements need one.

    Returns:
        A batch of the same shape.

    Raises:
        As the scalar function does, with the failing element's position.
    """
    return _unary[_float_atanh, _ball_atanh, _complex_atanh, _complex_ball_atanh](value, context)


def gamma[V: _UnaryBatch, //](value: V, *, context: _ContextOf[V.Element] = _ContextOf[V.Element]()) raises -> _Stored[V, _Mapped[V.Element]]:
    """The gamma function of every real element or ball, like `scipy.special.gamma`.

    Parameters:
        V: The dense or sparse batch type, inferred.

    Args:
        value: The dense or sparse batch.
        context: The family's context, as for the scalar function; exact
            elements need one.

    Returns:
        A batch of the same shape.

    Raises:
        As the scalar function does, with the failing element's position.
    """
    return _real_unary[_float_gamma, _ball_gamma](value, context)


def gammaln[V: _UnaryBatch, //](value: V, *, context: _ContextOf[V.Element] = _ContextOf[V.Element]()) raises -> _Stored[V, _Mapped[V.Element]]:
    """`log|gamma(x)|` of every real element or ball, like `scipy.special.gammaln`.

    Parameters:
        V: The dense or sparse batch type, inferred.

    Args:
        value: The dense or sparse batch.
        context: The family's context, as for the scalar function; exact
            elements need one.

    Returns:
        A batch of the same shape.

    Raises:
        As the scalar function does, with the failing element's position.
    """
    return _real_unary[_float_gammaln, _ball_gammaln](value, context)


def digamma[V: _UnaryBatch, //](value: V, *, context: _ContextOf[V.Element] = _ContextOf[V.Element]()) raises -> _Stored[V, _Mapped[V.Element]]:
    """The digamma function of every real element or ball, like `scipy.special.digamma`.

    Parameters:
        V: The dense or sparse batch type, inferred.

    Args:
        value: The dense or sparse batch.
        context: The family's context, as for the scalar function; exact
            elements need one.

    Returns:
        A batch of the same shape.

    Raises:
        As the scalar function does, with the failing element's position.
    """
    return _real_unary[_float_digamma, _ball_digamma](value, context)


def erf[V: _UnaryBatch, //](value: V, *, context: _ContextOf[V.Element] = _ContextOf[V.Element]()) raises -> _Stored[V, _Mapped[V.Element]]:
    """The error function of every real element or ball, like `scipy.special.erf`.

    Parameters:
        V: The dense or sparse batch type, inferred.

    Args:
        value: The dense or sparse batch.
        context: The family's context, as for the scalar function; exact
            elements need one.

    Returns:
        A batch of the same shape.

    Raises:
        As the scalar function does, with the failing element's position.
    """
    return _real_unary[_float_erf, _ball_erf](value, context)


def erfc[V: _UnaryBatch, //](value: V, *, context: _ContextOf[V.Element] = _ContextOf[V.Element]()) raises -> _Stored[V, _Mapped[V.Element]]:
    """The complementary error function of every real element or ball, like `scipy.special.erfc`.

    Parameters:
        V: The dense or sparse batch type, inferred.

    Args:
        value: The dense or sparse batch.
        context: The family's context, as for the scalar function; exact
            elements need one.

    Returns:
        A batch of the same shape.

    Raises:
        As the scalar function does, with the failing element's position.
    """
    return _real_unary[_float_erfc, _ball_erfc](value, context)


def erfi[V: _UnaryBatch, //](value: V, *, context: _ContextOf[V.Element] = _ContextOf[V.Element]()) raises -> _Stored[V, _Mapped[V.Element]]:
    """The imaginary error function of every real element or ball, like `scipy.special.erfi`.

    Parameters:
        V: The dense or sparse batch type, inferred.

    Args:
        value: The dense or sparse batch.
        context: The family's context, as for the scalar function; exact
            elements need one.

    Returns:
        A batch of the same shape.

    Raises:
        As the scalar function does, with the failing element's position.
    """
    return _real_unary[_float_erfi, _ball_erfi](value, context)


def erfinv[V: _UnaryBatch, //](value: V, *, context: _ContextOf[V.Element] = _ContextOf[V.Element]()) raises -> _Stored[V, _Mapped[V.Element]]:
    """The inverse error function of every real element or ball, like `scipy.special.erfinv`.

    Parameters:
        V: The dense or sparse batch type, inferred.

    Args:
        value: The dense or sparse batch.
        context: The family's context, as for the scalar function; exact
            elements need one.

    Returns:
        A batch of the same shape.

    Raises:
        As the scalar function does, with the failing element's position.
    """
    return _real_unary[_float_erfinv, _ball_erfinv](value, context)


def expi[V: _UnaryBatch, //](value: V, *, context: _ContextOf[V.Element] = _ContextOf[V.Element]()) raises -> _Stored[V, _Mapped[V.Element]]:
    """The exponential integral Ei of every real element or ball, like `scipy.special.expi`.

    Parameters:
        V: The dense or sparse batch type, inferred.

    Args:
        value: The dense or sparse batch.
        context: The family's context, as for the scalar function; exact
            elements need one.

    Returns:
        A batch of the same shape.

    Raises:
        As the scalar function does, with the failing element's position.
    """
    return _real_unary[_float_expi, _ball_expi](value, context)


def sici[V: _UnaryBatch, //](value: V, *, context: _ContextOf[V.Element] = _ContextOf[V.Element]()) raises -> Tuple[_Stored[V, _Mapped[V.Element]], _Stored[V, _Mapped[V.Element]]]:
    """The sine and cosine integrals of every real element or ball, like `scipy.special.sici`.

    Parameters:
        V: The dense or sparse batch type, inferred.

    Args:
        value: The dense or sparse batch.
        context: The family's context, as for the scalar function; exact
            elements need one.

    Returns:
        A batch of each result, both of the same shape.

    Raises:
        As the scalar function does, with the failing element's position.
    """
    return _real_unary_pair[_float_sici, _ball_sici](value, context)


def shichi[V: _UnaryBatch, //](value: V, *, context: _ContextOf[V.Element] = _ContextOf[V.Element]()) raises -> Tuple[_Stored[V, _Mapped[V.Element]], _Stored[V, _Mapped[V.Element]]]:
    """The hyperbolic sine and cosine integrals of every real element or ball, like `scipy.special.shichi`.

    Parameters:
        V: The dense or sparse batch type, inferred.

    Args:
        value: The dense or sparse batch.
        context: The family's context, as for the scalar function; exact
            elements need one.

    Returns:
        A batch of each result, both of the same shape.

    Raises:
        As the scalar function does, with the failing element's position.
    """
    return _real_unary_pair[_float_shichi, _ball_shichi](value, context)


def fresnel[V: _UnaryBatch, //](value: V, *, context: _ContextOf[V.Element] = _ContextOf[V.Element]()) raises -> Tuple[_Stored[V, _Mapped[V.Element]], _Stored[V, _Mapped[V.Element]]]:
    """The Fresnel integrals `(S, C)` of every real element or ball, like `scipy.special.fresnel`.

    Parameters:
        V: The dense or sparse batch type, inferred.

    Args:
        value: The dense or sparse batch.
        context: The family's context, as for the scalar function; exact
            elements need one.

    Returns:
        A batch of each result, both of the same shape.

    Raises:
        As the scalar function does, with the failing element's position.
    """
    return _real_unary_pair[_float_fresnel, _ball_fresnel](value, context)


def softplus[V: _UnaryBatch, //](value: V, *, context: _ContextOf[V.Element] = _ContextOf[V.Element]()) raises -> _Stored[V, _Mapped[V.Element]]:
    """Compute `log(1 + exp(x))` for each element without forming large exponentials.

    The result keeps the input shape. Sparse inputs keep sparse storage.

    Parameters:
        V: The inferred dense or sparse batch type.

    Args:
        value: The real input.
        context: The scalar context for each element. Exact inputs require one.

    Returns:
        A batch of rounded values or enclosing balls.

    Raises:
        On a scalar error.
    """
    return _real_unary[_float_softplus, _ball_softplus](value, context)


def expit[V: _UnaryBatch, //](value: V, *, context: _ContextOf[V.Element] = _ContextOf[V.Element]()) raises -> _Stored[V, _Mapped[V.Element]]:
    """Compute the logistic sigmoid `1 / (1 + exp(-x))` elementwise.

    The result keeps the input shape. Sparse inputs keep sparse storage.

    Parameters:
        V: The inferred dense or sparse batch type.

    Args:
        value: The log odds.
        context: The scalar context for each element. Exact inputs require one.

    Returns:
        A batch of rounded values or enclosing balls.

    Raises:
        On a scalar error.
    """
    return _real_unary[_float_expit, _ball_expit](value, context)


def log_expit[V: _UnaryBatch, //](value: V, *, context: _ContextOf[V.Element] = _ContextOf[V.Element]()) raises -> _Stored[V, _Mapped[V.Element]]:
    """Compute the natural logarithm of the logistic sigmoid elementwise.

    The result keeps the input shape. Sparse inputs keep sparse storage.

    Parameters:
        V: The inferred dense or sparse batch type.

    Args:
        value: The log odds.
        context: The scalar context for each element. Exact inputs require one.

    Returns:
        A batch of rounded values or enclosing balls.

    Raises:
        On a scalar error.
    """
    return _real_unary[_float_log_expit, _ball_log_expit](value, context)


def logit[V: _UnaryBatch, //](value: V, *, context: _ContextOf[V.Element] = _ContextOf[V.Element]()) raises -> _Stored[V, _Mapped[V.Element]]:
    """Compute the log odds `log(x / (1 - x))` elementwise.

    The result keeps the input shape. Sparse inputs keep sparse storage.

    Parameters:
        V: The inferred dense or sparse batch type.

    Args:
        value: The probability.
        context: The scalar context for each element. Exact inputs require one.

    Returns:
        A batch of rounded values or enclosing balls.

    Raises:
        On a scalar error.
    """
    return _real_unary[_float_logit, _ball_logit](value, context)


def entr[V: _UnaryBatch, //](value: V, *, context: _ContextOf[V.Element] = _ContextOf[V.Element]()) raises -> _Stored[V, _Mapped[V.Element]]:
    """Compute the entropy contribution `-x * log(x)` elementwise.

    The result keeps the input shape. Sparse inputs keep sparse storage.

    Parameters:
        V: The inferred dense or sparse batch type.

    Args:
        value: The nonnegative weight.
        context: The scalar context for each element. Exact inputs require one.

    Returns:
        A batch of rounded values or enclosing balls.

    Raises:
        On a scalar error.
    """
    return _real_unary[_float_entr, _ball_entr](value, context)


def ndtr[V: _UnaryBatch, //](value: V, *, context: _ContextOf[V.Element] = _ContextOf[V.Element]()) raises -> _Stored[V, _Mapped[V.Element]]:
    """The standard normal distribution function of every real element or ball, like `scipy.special.ndtr`.

    Parameters:
        V: The dense or sparse batch type, inferred.

    Args:
        value: The dense or sparse batch.
        context: The family's context, as for the scalar function; exact
            elements need one.

    Returns:
        A batch of the same shape.

    Raises:
        As the scalar function does, with the failing element's position.
    """
    return _real_unary[_float_ndtr, _ball_ndtr](value, context)


def log_ndtr[V: _UnaryBatch, //](value: V, *, context: _ContextOf[V.Element] = _ContextOf[V.Element]()) raises -> _Stored[V, _Mapped[V.Element]]:
    """The logarithm of `ndtr` of every real element or ball, like `scipy.special.log_ndtr`.

    Parameters:
        V: The dense or sparse batch type, inferred.

    Args:
        value: The dense or sparse batch.
        context: The family's context, as for the scalar function; exact
            elements need one.

    Returns:
        A batch of the same shape.

    Raises:
        As the scalar function does, with the failing element's position.
    """
    return _real_unary[_float_log_ndtr, _ball_log_ndtr](value, context)


def ndtri[V: _UnaryBatch, //](value: V, *, context: _ContextOf[V.Element] = _ContextOf[V.Element]()) raises -> _Stored[V, _Mapped[V.Element]]:
    """The inverse of `ndtr` of every real element or ball, like `scipy.special.ndtri`.

    Parameters:
        V: The dense or sparse batch type, inferred.

    Args:
        value: The dense or sparse batch.
        context: The family's context, as for the scalar function; exact
            elements need one.

    Returns:
        A batch of the same shape.

    Raises:
        As the scalar function does, with the failing element's position.
    """
    return _real_unary[_float_ndtri, _ball_ndtri](value, context)


def add[A: _MathInput & ImplicitlyCopyable & Deinitable, B: _MathInput & ImplicitlyCopyable & Deinitable, //](left: A, right: B) raises -> _Result[_Arithmetic[A, B, Integer], A, B]:
    """`left + right` elementwise, like `numpy.add`.

    Integers and Rationals stay exact; a Float value gives Floats rounded once
    to the operands' format, a Complex value Complex numbers, a ball balls.

    Parameters:
        A: The type of `left`, inferred.
        B: The type of `right`, inferred.

    Args:
        left: A batch or a scalar.
        right: A batch or a scalar; at least one argument is a batch.

    Returns:
        A batch of the broadcast shape.

    Raises:
        When the shapes do not broadcast, or as the scalar function does.
    """
    comptime assert not ((_Sparse[A] or _Sparse[B]) and (_Batched[A] or _Batched[B])), (
        "add cannot mix SparseBatch and Batch operands. "
        "For small inputs, convert explicitly with to_dense(max_elements=...)."
    )
    return _arithmetic[Integer, _ADD, _integer_add, _rational_add, _float_add, _complex_add, _ball_add, _complex_ball_add](left, right)


def add[A: _MathInput & ImplicitlyCopyable & Deinitable, B: _MathInput & ImplicitlyCopyable & Deinitable, C: ImplicitlyCopyable, //](left: A, right: B, *, context: C) raises -> _Result[_WithContext[_Arithmetic[A, B, Integer], C], A, B]:
    """`left + right` elementwise, rounding each sum once using `context` (Float, Complex, or Ball)."""
    comptime assert not ((_Sparse[A] or _Sparse[B]) and (_Batched[A] or _Batched[B])), (
        "add cannot mix SparseBatch and Batch operands. "
        "For small inputs, convert explicitly with to_dense(max_elements=...)."
    )
    return _rounded_arithmetic[_float_add, _complex_add, _ball_add, _complex_ball_add](left, right, context)


def subtract[A: _MathInput & ImplicitlyCopyable & Deinitable, B: _MathInput & ImplicitlyCopyable & Deinitable, //](left: A, right: B) raises -> _Result[_Arithmetic[A, B, Integer], A, B]:
    """`left - right` elementwise, like `numpy.subtract`; families as for `add`.

    Parameters:
        A: The type of `left`, inferred.
        B: The type of `right`, inferred.

    Args:
        left: A batch or a scalar.
        right: A batch or a scalar; at least one argument is a batch.

    Returns:
        A batch of the broadcast shape.

    Raises:
        When the shapes do not broadcast, or as the scalar function does.
    """
    comptime assert not ((_Sparse[A] or _Sparse[B]) and (_Batched[A] or _Batched[B])), (
        "subtract cannot mix SparseBatch and Batch operands. "
        "For small inputs, convert explicitly with to_dense(max_elements=...)."
    )
    return _arithmetic[Integer, _SUBTRACT, _integer_subtract, _rational_subtract, _float_subtract, _complex_subtract, _ball_subtract, _complex_ball_subtract](left, right)


def subtract[A: _MathInput & ImplicitlyCopyable & Deinitable, B: _MathInput & ImplicitlyCopyable & Deinitable, C: ImplicitlyCopyable, //](left: A, right: B, *, context: C) raises -> _Result[_WithContext[_Arithmetic[A, B, Integer], C], A, B]:
    """`left - right` elementwise, each difference rounded once with `context`, as for `add`."""
    comptime assert not ((_Sparse[A] or _Sparse[B]) and (_Batched[A] or _Batched[B])), (
        "subtract cannot mix SparseBatch and Batch operands. "
        "For small inputs, convert explicitly with to_dense(max_elements=...)."
    )
    return _rounded_arithmetic[_float_subtract, _complex_subtract, _ball_subtract, _complex_ball_subtract](left, right, context)


def multiply[A: _MathInput & ImplicitlyCopyable & Deinitable, B: _MathInput & ImplicitlyCopyable & Deinitable, //](left: A, right: B) raises -> _Result[_Arithmetic[A, B, Integer], A, B]:
    """`left * right` elementwise, like `numpy.multiply`; families as for `add`.

    Parameters:
        A: The type of `left`, inferred.
        B: The type of `right`, inferred.

    Args:
        left: A batch or a scalar.
        right: A batch or a scalar; at least one argument is a batch.

    Returns:
        A batch of the broadcast shape.

    Raises:
        When the shapes do not broadcast, or as the scalar function does.
    """
    comptime assert not ((_Sparse[A] or _Sparse[B]) and (_Batched[A] or _Batched[B])), (
        "multiply cannot mix SparseBatch and Batch operands. "
        "For small inputs, convert explicitly with to_dense(max_elements=...)."
    )
    return _arithmetic[Integer, _MULTIPLY, _integer_multiply, _rational_multiply, _float_multiply, _complex_multiply, _ball_multiply, _complex_ball_multiply](left, right)


def multiply[A: _MathInput & ImplicitlyCopyable & Deinitable, B: _MathInput & ImplicitlyCopyable & Deinitable, C: ImplicitlyCopyable, //](left: A, right: B, *, context: C) raises -> _Result[_WithContext[_Arithmetic[A, B, Integer], C], A, B]:
    """`left * right` elementwise, each product rounded once with `context`, as for `add`."""
    comptime assert not ((_Sparse[A] or _Sparse[B]) and (_Batched[A] or _Batched[B])), (
        "multiply cannot mix SparseBatch and Batch operands. "
        "For small inputs, convert explicitly with to_dense(max_elements=...)."
    )
    return _rounded_arithmetic[_float_multiply, _complex_multiply, _ball_multiply, _complex_ball_multiply](left, right, context)


def divide[A: _MathInput & ImplicitlyCopyable & Deinitable, B: _MathInput & ImplicitlyCopyable & Deinitable, //](left: A, right: B) raises -> _Result[_Arithmetic[A, B, Rational], A, B]:
    """`left / right` elementwise, like `numpy.divide`: Integers give exact
    Rationals; other families as for `add`.

    Parameters:
        A: The type of `left`, inferred.
        B: The type of `right`, inferred.

    Args:
        left: A batch or a scalar.
        right: A batch or a scalar; at least one argument is a batch.

    Returns:
        A batch of the broadcast shape.

    Raises:
        On division by zero of exact values, when the shapes do not broadcast,
        or as the scalar function does.
    """
    comptime assert not ((_Sparse[A] or _Sparse[B]) and (_Batched[A] or _Batched[B])), (
        "divide cannot mix SparseBatch and Batch operands. "
        "For small inputs, convert explicitly with to_dense(max_elements=...)."
    )
    return _arithmetic[Rational, _DIVIDE, _integer_divide, _rational_divide, _float_divide, _complex_divide, _ball_divide, _complex_ball_divide](left, right)


def divide[A: _MathInput & ImplicitlyCopyable & Deinitable, B: _MathInput & ImplicitlyCopyable & Deinitable, C: ImplicitlyCopyable, //](left: A, right: B, *, context: C) raises -> _Result[_WithContext[_Arithmetic[A, B, Integer], C], A, B]:
    """`left / right` elementwise, each quotient rounded once with `context`, as for `add`."""
    comptime assert not ((_Sparse[A] or _Sparse[B]) and (_Batched[A] or _Batched[B])), (
        "divide cannot mix SparseBatch and Batch operands. "
        "For small inputs, convert explicitly with to_dense(max_elements=...)."
    )
    return _rounded_arithmetic[_float_divide, _complex_divide, _ball_divide, _complex_ball_divide](left, right, context)


def maximum[A: _MathInput & ImplicitlyCopyable & Deinitable, B: _MathInput & ImplicitlyCopyable & Deinitable, //](left: A, right: B) raises -> _Result[_Arithmetic[A, B, Integer], A, B]:
    """The larger of each pair, like `numpy.maximum`; a NaN wins, as in numpy.

    Exact families stay exact. Real families and balls only.

    Parameters:
        A: The type of `left`, inferred.
        B: The type of `right`, inferred.

    Args:
        left: A batch or a scalar.
        right: A batch or a scalar; at least one argument is a batch.

    Returns:
        A batch of the broadcast shape.

    Raises:
        When the shapes do not broadcast, or as the scalar function does.
    """
    comptime assert not ((_Sparse[A] or _Sparse[B]) and (_Batched[A] or _Batched[B])), (
        "maximum cannot mix SparseBatch and Batch operands. "
        "For small inputs, convert explicitly with to_dense(max_elements=...)."
    )
    return _ordered[_integer_maximum, _rational_maximum, _float_maximum, _ball_maximum](left, right)


def maximum[A: _MathInput & ImplicitlyCopyable & Deinitable, B: _MathInput & ImplicitlyCopyable & Deinitable, C: ImplicitlyCopyable, //](left: A, right: B, *, context: C) raises -> _Result[_WithContext[_Arithmetic[A, B, Integer], C], A, B]:
    """The larger of each pair, rounded once with `context`."""
    comptime assert not ((_Sparse[A] or _Sparse[B]) and (_Batched[A] or _Batched[B])), (
        "maximum cannot mix SparseBatch and Batch operands. "
        "For small inputs, convert explicitly with to_dense(max_elements=...)."
    )
    return _ordered_with[_float_maximum, _ball_maximum](left, right, context)


def minimum[A: _MathInput & ImplicitlyCopyable & Deinitable, B: _MathInput & ImplicitlyCopyable & Deinitable, //](left: A, right: B) raises -> _Result[_Arithmetic[A, B, Integer], A, B]:
    """The smaller of each pair, like `numpy.minimum`; as for `maximum`.

    Parameters:
        A: The type of `left`, inferred.
        B: The type of `right`, inferred.

    Args:
        left: A batch or a scalar.
        right: A batch or a scalar; at least one argument is a batch.

    Returns:
        A batch of the broadcast shape.

    Raises:
        When the shapes do not broadcast, or as the scalar function does.
    """
    comptime assert not ((_Sparse[A] or _Sparse[B]) and (_Batched[A] or _Batched[B])), (
        "minimum cannot mix SparseBatch and Batch operands. "
        "For small inputs, convert explicitly with to_dense(max_elements=...)."
    )
    return _ordered[_integer_minimum, _rational_minimum, _float_minimum, _ball_minimum](left, right)


def minimum[A: _MathInput & ImplicitlyCopyable & Deinitable, B: _MathInput & ImplicitlyCopyable & Deinitable, C: ImplicitlyCopyable, //](left: A, right: B, *, context: C) raises -> _Result[_WithContext[_Arithmetic[A, B, Integer], C], A, B]:
    """The smaller of each pair, rounded once with `context`."""
    comptime assert not ((_Sparse[A] or _Sparse[B]) and (_Batched[A] or _Batched[B])), (
        "minimum cannot mix SparseBatch and Batch operands. "
        "For small inputs, convert explicitly with to_dense(max_elements=...)."
    )
    return _ordered_with[_float_minimum, _ball_minimum](left, right, context)


def clip[A: _MathInput & ImplicitlyCopyable & Deinitable, B: _MathInput & ImplicitlyCopyable & Deinitable, D: _MathInput & ImplicitlyCopyable & Deinitable, //](value: A, a_min: B, a_max: D) raises -> _Result[_Clipped[A, B, D], A, B, D]:
    """Each value limited to `[a_min, a_max]`, like `numpy.clip`.

    Exact families stay exact. Real families and balls only.

    Parameters:
        A: The type of `value`, inferred.
        B: The type of `a_min`, inferred.
        D: The type of `a_max`, inferred.

    Args:
        value: A batch or a scalar.
        a_min: The lower bounds: a batch or a scalar.
        a_max: The upper bounds: a batch or a scalar; at least one argument is a batch.

    Returns:
        A batch of the broadcast shape.

    Raises:
        When the shapes do not broadcast, or as the scalar function does.
    """
    comptime assert not ((_Sparse[A] or _Sparse[B] or _Sparse[D]) and (_Batched[A] or _Batched[B] or _Batched[D])), (
        "clip cannot mix SparseBatch and Batch operands. "
        "For small inputs, convert explicitly with to_dense(max_elements=...)."
    )
    return _lift_clip(value, a_min, a_max)


def clip[A: _MathInput & ImplicitlyCopyable & Deinitable, B: _MathInput & ImplicitlyCopyable & Deinitable, D: _MathInput & ImplicitlyCopyable & Deinitable, C: ImplicitlyCopyable, //](value: A, a_min: B, a_max: D, *, context: C) raises -> _Result[_WithContext[_Clipped[A, B, D], C], A, B, D]:
    """Each value limited to `[a_min, a_max]`, rounded once with `context`."""
    comptime assert not ((_Sparse[A] or _Sparse[B] or _Sparse[D]) and (_Batched[A] or _Batched[B] or _Batched[D])), (
        "clip cannot mix SparseBatch and Batch operands. "
        "For small inputs, convert explicitly with to_dense(max_elements=...)."
    )
    return _lift_clip(value, a_min, a_max, context=context)


def reciprocal[V: _UnaryBatch, //](value: V) raises -> _Stored[V, Rational if V.Element == Integer else V.Element]:
    """`1 / x` elementwise, like `numpy.reciprocal`: Integers give exact
    Rationals, Rationals stay exact, the other families keep theirs.

    Parameters:
        V: The dense or sparse batch type, inferred.

    Args:
        value: The dense or sparse batch.

    Returns:
        A batch of the same shape.

    Raises:
        As the scalar function does, with the failing element's position.
    """
    return _lift_reciprocal(value)


def reciprocal[V: _UnaryBatch, C: ImplicitlyCopyable, //](value: V, *, context: C) raises -> _Stored[V, _WithContext[V.Element, C]]:
    """`1 / x` elementwise, each rounded once with `context`, as for `add`."""
    return _lift_reciprocal(value, context=context)


def abs[V: _UnaryBatch, //](value: V, *, context: _MagnitudeContext[V.Element] = _MagnitudeContext[V.Element]()) raises -> _Stored[V, _Magnitude[V.Element]]:
    """The absolute value of every element, like `numpy.abs`.

    Integers, Rationals and Floats keep their family exactly; Complex numbers
    give their magnitudes as Floats rounded once, and balls give balls.

    Parameters:
        V: The dense or sparse batch type, inferred.

    Args:
        value: The dense or sparse batch.
        context: The rounding of Complex magnitudes, or the ball context; none
            for the other families.

    Returns:
        A batch of the same shape.

    Raises:
        As the scalar function does, with the failing element's position.
    """
    return _lift_abs(value, context=context)


def floor[V: _UnaryBatch, //](value: V) raises -> _Stored[V, Integer]:
    """The largest Integer at most each element, exactly, like `numpy.floor`
    but with Integer results.

    Parameters:
        V: The dense or sparse batch type, inferred: Integer, Rational or Float.

    Args:
        value: The dense or sparse batch.

    Returns:
        Integers, in a batch of the same shape.

    Raises:
        For a NaN or an infinity among Float elements.
    """
    return _integral[_integer_floor, _rational_floor, _float_floor](value)


def ceil[V: _UnaryBatch, //](value: V) raises -> _Stored[V, Integer]:
    """The smallest Integer at least each element, exactly, like `numpy.ceil`.

    Parameters:
        V: The dense or sparse batch type, inferred.

    Args:
        value: The dense or sparse batch.

    Returns:
        Integers, in a batch of the same shape.

    Raises:
        For a NaN or an infinity among Float elements.
    """
    return _integral[_integer_ceil, _rational_ceil, _float_ceil](value)


def trunc[V: _UnaryBatch, //](value: V) raises -> _Stored[V, Integer]:
    """Each element rounded toward zero to an Integer, like `numpy.trunc`.

    Parameters:
        V: The dense or sparse batch type, inferred.

    Args:
        value: The dense or sparse batch.

    Returns:
        Integers, in a batch of the same shape.

    Raises:
        For a NaN or an infinity among Float elements.
    """
    return _integral[_integer_trunc, _rational_trunc, _float_trunc](value)


def round[V: _UnaryBatch, //](value: V) raises -> _Stored[V, Integer]:
    """Each element rounded to the nearest Integer, ties to even, like `numpy.round`.

    Parameters:
        V: The dense or sparse batch type, inferred.

    Args:
        value: The dense or sparse batch.

    Returns:
        Integers, in a batch of the same shape.

    Raises:
        For a NaN or an infinity among Float elements.
    """
    return _integral[_integer_round, _rational_round, _float_round](value)


def conjugate[V: _UnaryBatch, //](value: V) raises -> _Stored[V, V.Element]:
    """The complex conjugate of every element, like `numpy.conjugate`.

    Parameters:
        V: The dense or sparse batch type, inferred.

    Args:
        value: The dense or sparse batch.

    Returns:
        A batch of the same shape.

    Raises:
        Only on a checked size error.
    """
    return _lift_conjugate(value)


def real[V: _UnaryBatch, //](value: V) raises -> _Stored[V, _Magnitude[V.Element]]:
    """The real part of every element, like `numpy.real`: Floats or balls.

    Parameters:
        V: The dense or sparse batch type, inferred.

    Args:
        value: The dense or sparse batch.

    Returns:
        A batch of the same shape.

    Raises:
        Only on a checked size error.
    """
    return _lift_real(value)


def imag[V: _UnaryBatch, //](value: V) raises -> _Stored[V, _Magnitude[V.Element]]:
    """The imaginary part of every element, like `numpy.imag`: Floats or balls.

    Parameters:
        V: The dense or sparse batch type, inferred.

    Args:
        value: The dense or sparse batch.

    Returns:
        A batch of the same shape.

    Raises:
        Only on a checked size error.
    """
    return _lift_imag(value)


def angle[V: _UnaryBatch, //](value: V, *, context: _MagnitudeContext[V.Element] = _MagnitudeContext[V.Element]()) raises -> _Stored[V, _Magnitude[V.Element]]:
    """The argument of every element in `(-pi, pi]`, like `numpy.angle`:
    Floats rounded once, or balls.

    Parameters:
        V: The dense or sparse batch type, inferred.

    Args:
        value: The dense or sparse batch.
        context: The family's context, as for the scalar function; exact
            elements need one.

    Returns:
        A batch of the same shape.

    Raises:
        As the scalar function does, with the failing element's position.
    """
    return _lift_angle(value, context=context)


def pow_int[A: _MathInput & ImplicitlyCopyable & Deinitable, B: _MathInput & ImplicitlyCopyable & Deinitable, //](value: A, exponent: B, *, context: _ContextOf[_Pair[A, B]] = _ContextOf[_Pair[A, B]]()) raises -> _Result[_Pair[A, B], A, B]:
    """Each value to an Integer power, rounded once.

    Exact values give Floats under a context; Complex values, Complex numbers;
    balls, balls.

    Parameters:
        A: The type of `value`, inferred.
        B: The type of `exponent`, inferred.

    Args:
        value: A batch or a scalar of any family.
        exponent: Integers: a batch or a scalar.
        context: The family's context; exact values need one.

    Returns:
        A batch of the broadcast shape.

    Raises:
        When the shapes do not broadcast, or as the scalar function does.
    """
    comptime assert not ((_Sparse[A] or _Sparse[B]) and (_Batched[A] or _Batched[B])), (
        "pow_int cannot mix SparseBatch and Batch operands. "
        "For small inputs, convert explicitly with to_dense(max_elements=...)."
    )
    return _binary[_float_pow_int, _ball_pow_int, _complex_pow_int, _complex_ball_pow_int](value, exponent, context)


def pow[A: _MathInput & ImplicitlyCopyable & Deinitable, B: _MathInput & ImplicitlyCopyable & Deinitable, //](base: A, exponent: B, *, context: _ContextOf[_Pair[A, B]] = _ContextOf[_Pair[A, B]]()) raises -> _Result[_Pair[A, B], A, B]:
    """`base ** exponent` elementwise, like `numpy.power`, for real, Complex and ball values.

    Parameters:
        A: The type of `base`, inferred.
        B: The type of `exponent`, inferred.

    Args:
        base: A batch or a scalar.
        exponent: A batch or a scalar; at least one argument is a batch.
        context: The family's context; exact values need one.

    Returns:
        A batch of the broadcast shape.

    Raises:
        When the shapes do not broadcast, or as the scalar function does.
    """
    comptime assert not ((_Sparse[A] or _Sparse[B]) and (_Batched[A] or _Batched[B])), (
        "pow cannot mix SparseBatch and Batch operands. "
        "For small inputs, convert explicitly with to_dense(max_elements=...)."
    )
    return _binary[_float_pow, _ball_pow, _complex_pow, _complex_ball_pow](base, exponent, context)


def rootn[V: _UnaryBatch, //](value: V, n: Int, *, context: _ContextOf[V.Element] = _ContextOf[V.Element]()) raises -> _Stored[V, _Mapped[V.Element]]:
    """The real `n`th root of every real element or ball.

    Parameters:
        V: The dense or sparse batch type, inferred.

    Args:
        value: The dense or sparse batch.
        n: The degree of the root.
        context: The family's context, as for the scalar function; exact
            elements need one.

    Returns:
        A batch of the same shape.

    Raises:
        As the scalar function does, with the failing element's position.
    """
    return _lift_rootn(value, n, context=context)


def lambertw[V: _UnaryBatch, //](value: V, *, k: Int = 0, context: _ContextOf[V.Element] = _ContextOf[V.Element]()) raises -> _Stored[V, _Mapped[V.Element]]:
    """Branch `k` of the Lambert W function of every real element or ball, like `scipy.special.lambertw`.

    Parameters:
        V: The dense or sparse batch type, inferred.

    Args:
        value: The dense or sparse batch.
        k: The branch.
        context: The family's context, as for the scalar function; exact
            elements need one.

    Returns:
        A batch of the same shape.

    Raises:
        As the scalar function does, with the failing element's position.
    """
    return _lift_lambertw(value, k=k, context=context)


def atan2[A: _MathInput & ImplicitlyCopyable & Deinitable, B: _MathInput & ImplicitlyCopyable & Deinitable, //](y: A, x: B, *, context: _ContextOf[_Pair[A, B]] = _ContextOf[_Pair[A, B]]()) raises -> _Result[_Pair[A, B], A, B]:
    """The angle of each point `(x, y)`, like `numpy.arctan2`.

    Two-argument functions broadcast their arguments; either may be a scalar.

    Parameters:
        A: The type of `y`, inferred.
        B: The type of `x`, inferred.

    Args:
        y: A batch or a scalar.
        x: A batch or a scalar; at least one argument is a batch.
        context: The family's context; exact values need one.

    Returns:
        A batch of the broadcast shape: Floats, or balls if either argument holds balls.

    Raises:
        When the shapes do not broadcast, or as the scalar function does.
    """
    comptime assert not ((_Sparse[A] or _Sparse[B]) and (_Batched[A] or _Batched[B])), (
        "atan2 cannot mix SparseBatch and Batch operands. "
        "For small inputs, convert explicitly with to_dense(max_elements=...)."
    )
    return _real_binary[_float_atan2, _ball_atan2](y, x, context)


def logaddexp[A: _MathInput & ImplicitlyCopyable & Deinitable, B: _MathInput & ImplicitlyCopyable & Deinitable, //](x: A, y: B, *, context: _ContextOf[_Pair[A, B]] = _ContextOf[_Pair[A, B]]()) raises -> _Result[_Pair[A, B], A, B]:
    """Add each pair of weights in log space with `log(exp(x) + exp(y))`.

    Operands broadcast across trailing dimensions. Sparse inputs can be
    combined with scalars or other sparse inputs.

    Parameters:
        A: The inferred type of `x`.
        B: The inferred type of `y`.

    Args:
        x: The first log weight.
        y: The second log weight.
        context: The scalar context for each element. Exact inputs require one.

    Returns:
        A batch of rounded values or enclosing balls.

    Raises:
        On a scalar error or incompatible input shapes.
    """
    comptime assert not ((_Sparse[A] or _Sparse[B]) and (_Batched[A] or _Batched[B])), (
        "logaddexp cannot mix SparseBatch and Batch operands. "
        "For small inputs, convert explicitly with to_dense(max_elements=...)."
    )
    return _real_binary[_float_logaddexp, _ball_logaddexp](x, y, context)


def xlogy[A: _MathInput & ImplicitlyCopyable & Deinitable, B: _MathInput & ImplicitlyCopyable & Deinitable, //](x: A, y: B, *, context: _ContextOf[_Pair[A, B]] = _ContextOf[_Pair[A, B]]()) raises -> _Result[_Pair[A, B], A, B]:
    """Compute `x * log(y)` for each pair, treating a zero weight as zero.

    Operands broadcast across trailing dimensions. Sparse inputs can be
    combined with scalars or other sparse inputs.

    Parameters:
        A: The inferred type of `x`.
        B: The inferred type of `y`.

    Args:
        x: The multiplier.
        y: The logarithm argument.
        context: The scalar context for each element. Exact inputs require one.

    Returns:
        A batch of rounded values or enclosing balls.

    Raises:
        On a scalar error or incompatible input shapes.
    """
    comptime assert not ((_Sparse[A] or _Sparse[B]) and (_Batched[A] or _Batched[B])), (
        "xlogy cannot mix SparseBatch and Batch operands. "
        "For small inputs, convert explicitly with to_dense(max_elements=...)."
    )
    return _real_binary[_float_xlogy, _ball_xlogy](x, y, context)


def xlog1py[A: _MathInput & ImplicitlyCopyable & Deinitable, B: _MathInput & ImplicitlyCopyable & Deinitable, //](x: A, y: B, *, context: _ContextOf[_Pair[A, B]] = _ContextOf[_Pair[A, B]]()) raises -> _Result[_Pair[A, B], A, B]:
    """Compute `x * log(1 + y)` for each pair, retaining small increments.

    Operands broadcast across trailing dimensions. Sparse inputs can be
    combined with scalars or other sparse inputs.

    Parameters:
        A: The inferred type of `x`.
        B: The inferred type of `y`.

    Args:
        x: The multiplier.
        y: The increment to one.
        context: The scalar context for each element. Exact inputs require one.

    Returns:
        A batch of rounded values or enclosing balls.

    Raises:
        On a scalar error or incompatible input shapes.
    """
    comptime assert not ((_Sparse[A] or _Sparse[B]) and (_Batched[A] or _Batched[B])), (
        "xlog1py cannot mix SparseBatch and Batch operands. "
        "For small inputs, convert explicitly with to_dense(max_elements=...)."
    )
    return _real_binary[_float_xlog1py, _ball_xlog1py](x, y, context)


def rel_entr[A: _MathInput & ImplicitlyCopyable & Deinitable, B: _MathInput & ImplicitlyCopyable & Deinitable, //](x: A, y: B, *, context: _ContextOf[_Pair[A, B]] = _ContextOf[_Pair[A, B]]()) raises -> _Result[_Pair[A, B], A, B]:
    """Compute the relative entropy term `x * log(x / y)` elementwise.

    Operands broadcast across trailing dimensions. Sparse inputs can be
    combined with scalars or other sparse inputs.

    Parameters:
        A: The inferred type of `x`.
        B: The inferred type of `y`.

    Args:
        x: The observed weight.
        y: The reference weight.
        context: The scalar context for each element. Exact inputs require one.

    Returns:
        A batch of rounded values or enclosing balls.

    Raises:
        On a scalar error or incompatible input shapes.
    """
    comptime assert not ((_Sparse[A] or _Sparse[B]) and (_Batched[A] or _Batched[B])), (
        "rel_entr cannot mix SparseBatch and Batch operands. "
        "For small inputs, convert explicitly with to_dense(max_elements=...)."
    )
    return _real_binary[_float_rel_entr, _ball_rel_entr](x, y, context)


def kl_div[A: _MathInput & ImplicitlyCopyable & Deinitable, B: _MathInput & ImplicitlyCopyable & Deinitable, //](x: A, y: B, *, context: _ContextOf[_Pair[A, B]] = _ContextOf[_Pair[A, B]]()) raises -> _Result[_Pair[A, B], A, B]:
    """Compute the divergence term `x * log(x / y) - x + y` elementwise.

    Operands broadcast across trailing dimensions. Sparse inputs can be
    combined with scalars or other sparse inputs.

    Parameters:
        A: The inferred type of `x`.
        B: The inferred type of `y`.

    Args:
        x: The observed weight.
        y: The reference weight.
        context: The scalar context for each element. Exact inputs require one.

    Returns:
        A batch of rounded values or enclosing balls.

    Raises:
        On a scalar error or incompatible input shapes.
    """
    comptime assert not ((_Sparse[A] or _Sparse[B]) and (_Batched[A] or _Batched[B])), (
        "kl_div cannot mix SparseBatch and Batch operands. "
        "For small inputs, convert explicitly with to_dense(max_elements=...)."
    )
    return _real_binary[_float_kl_div, _ball_kl_div](x, y, context)


def beta[A: _MathInput & ImplicitlyCopyable & Deinitable, B: _MathInput & ImplicitlyCopyable & Deinitable, //](a: A, b: B, *, context: _ContextOf[_Pair[A, B]] = _ContextOf[_Pair[A, B]]()) raises -> _Result[_Pair[A, B], A, B]:
    """The beta function of each pair, like `scipy.special.beta`.

    Parameters:
        A: The type of `a`, inferred.
        B: The type of `b`, inferred.

    Args:
        a: A batch or a scalar.
        b: A batch or a scalar; at least one argument is a batch.
        context: The family's context; exact values need one.

    Returns:
        A batch of the broadcast shape.

    Raises:
        When the shapes do not broadcast, or as the scalar function does.
    """
    comptime assert not ((_Sparse[A] or _Sparse[B]) and (_Batched[A] or _Batched[B])), (
        "beta cannot mix SparseBatch and Batch operands. "
        "For small inputs, convert explicitly with to_dense(max_elements=...)."
    )
    return _real_binary[_float_beta, _ball_beta](a, b, context)


def betaln[A: _MathInput & ImplicitlyCopyable & Deinitable, B: _MathInput & ImplicitlyCopyable & Deinitable, //](a: A, b: B, *, context: _ContextOf[_Pair[A, B]] = _ContextOf[_Pair[A, B]]()) raises -> _Result[_Pair[A, B], A, B]:
    """`log|beta(a, b)|` of each pair, like `scipy.special.betaln`.

    Parameters:
        A: The type of `a`, inferred.
        B: The type of `b`, inferred.

    Args:
        a: A batch or a scalar.
        b: A batch or a scalar; at least one argument is a batch.
        context: The family's context; exact values need one.

    Returns:
        A batch of the broadcast shape.

    Raises:
        When the shapes do not broadcast, or as the scalar function does.
    """
    comptime assert not ((_Sparse[A] or _Sparse[B]) and (_Batched[A] or _Batched[B])), (
        "betaln cannot mix SparseBatch and Batch operands. "
        "For small inputs, convert explicitly with to_dense(max_elements=...)."
    )
    return _real_binary[_float_betaln, _ball_betaln](a, b, context)


def poch[A: _MathInput & ImplicitlyCopyable & Deinitable, B: _MathInput & ImplicitlyCopyable & Deinitable, //](z: A, m: B, *, context: _ContextOf[_Pair[A, B]] = _ContextOf[_Pair[A, B]]()) raises -> _Result[_Pair[A, B], A, B]:
    """The Pochhammer symbol `(z)_m` of each pair, like `scipy.special.poch`.

    Parameters:
        A: The type of `z`, inferred.
        B: The type of `m`, inferred.

    Args:
        z: A batch or a scalar.
        m: A batch or a scalar; at least one argument is a batch.
        context: The family's context; exact values need one.

    Returns:
        A batch of the broadcast shape.

    Raises:
        When the shapes do not broadcast, or as the scalar function does.
    """
    comptime assert not ((_Sparse[A] or _Sparse[B]) and (_Batched[A] or _Batched[B])), (
        "poch cannot mix SparseBatch and Batch operands. "
        "For small inputs, convert explicitly with to_dense(max_elements=...)."
    )
    return _real_binary[_float_poch, _ball_poch](z, m, context)


def zeta[V: _UnaryBatch, //](x: V, *, context: _ContextOf[V.Element] = _ContextOf[V.Element]()) raises -> _Stored[V, _Mapped[V.Element]]:
    """The Riemann zeta function of every real element or ball, like `scipy.special.zeta` without `q`."""
    return _real_unary[_float_riemann, _ball_riemann](x, context)


def zeta[A: _MathInput & ImplicitlyCopyable & Deinitable, B: _MathInput & ImplicitlyCopyable & Deinitable, //](x: A, q: B, *, context: _ContextOf[_Pair[A, B]] = _ContextOf[_Pair[A, B]]()) raises -> _Result[_Pair[A, B], A, B]:
    """The Hurwitz zeta function `zeta(x, q)` of each pair, like `scipy.special.zeta`.

    Parameters:
        A: The type of `x`, inferred.
        B: The type of `q`, inferred.

    Args:
        x: A batch or a scalar.
        q: A batch or a scalar; at least one argument is a batch.
        context: The family's context; exact values need one.

    Returns:
        A batch of the broadcast shape.

    Raises:
        When the shapes do not broadcast, or as the scalar function does.
    """
    comptime assert not ((_Sparse[A] or _Sparse[B]) and (_Batched[A] or _Batched[B])), (
        "zeta cannot mix SparseBatch and Batch operands. "
        "For small inputs, convert explicitly with to_dense(max_elements=...)."
    )
    return _real_binary[_float_zeta, _ball_zeta](x, q, context)


def polygamma[A: _MathInput & ImplicitlyCopyable & Deinitable, B: _MathInput & ImplicitlyCopyable & Deinitable, //](n: A, x: B, *, context: _ContextOf[_Pair[A, B]] = _ContextOf[_Pair[A, B]]()) raises -> _Result[_Pair[A, B], A, B]:
    """The `n`th derivative of digamma at each `x`, like `scipy.special.polygamma`; `n` is Integers.

    Parameters:
        A: The type of `n`, inferred.
        B: The type of `x`, inferred.

    Args:
        n: The orders, Integers: a batch or a scalar.
        x: A batch or a scalar; at least one argument is a batch.
        context: The family's context; exact values need one.

    Returns:
        A batch of the broadcast shape.

    Raises:
        When the shapes do not broadcast, or as the scalar function does.
    """
    comptime assert not ((_Sparse[A] or _Sparse[B]) and (_Batched[A] or _Batched[B])), (
        "polygamma cannot mix SparseBatch and Batch operands. "
        "For small inputs, convert explicitly with to_dense(max_elements=...)."
    )
    return _real_binary[_float_polygamma, _ball_polygamma](n, x, context)


def gammainc[A: _MathInput & ImplicitlyCopyable & Deinitable, B: _MathInput & ImplicitlyCopyable & Deinitable, //](a: A, x: B, *, context: _ContextOf[_Pair[A, B]] = _ContextOf[_Pair[A, B]]()) raises -> _Result[_Pair[A, B], A, B]:
    """The regularized lower incomplete gamma function, like `scipy.special.gammainc`.

    Parameters:
        A: The type of `a`, inferred.
        B: The type of `x`, inferred.

    Args:
        a: A batch or a scalar.
        x: A batch or a scalar; at least one argument is a batch.
        context: The family's context; exact values need one.

    Returns:
        A batch of the broadcast shape.

    Raises:
        When the shapes do not broadcast, or as the scalar function does.
    """
    comptime assert not ((_Sparse[A] or _Sparse[B]) and (_Batched[A] or _Batched[B])), (
        "gammainc cannot mix SparseBatch and Batch operands. "
        "For small inputs, convert explicitly with to_dense(max_elements=...)."
    )
    return _real_binary[_float_gammainc, _ball_gammainc](a, x, context)


def gammaincc[A: _MathInput & ImplicitlyCopyable & Deinitable, B: _MathInput & ImplicitlyCopyable & Deinitable, //](a: A, x: B, *, context: _ContextOf[_Pair[A, B]] = _ContextOf[_Pair[A, B]]()) raises -> _Result[_Pair[A, B], A, B]:
    """The regularized upper incomplete gamma function, like `scipy.special.gammaincc`.

    Parameters:
        A: The type of `a`, inferred.
        B: The type of `x`, inferred.

    Args:
        a: A batch or a scalar.
        x: A batch or a scalar; at least one argument is a batch.
        context: The family's context; exact values need one.

    Returns:
        A batch of the broadcast shape.

    Raises:
        When the shapes do not broadcast, or as the scalar function does.
    """
    comptime assert not ((_Sparse[A] or _Sparse[B]) and (_Batched[A] or _Batched[B])), (
        "gammaincc cannot mix SparseBatch and Batch operands. "
        "For small inputs, convert explicitly with to_dense(max_elements=...)."
    )
    return _real_binary[_float_gammaincc, _ball_gammaincc](a, x, context)


def hyp1f1[A: _MathInput & ImplicitlyCopyable & Deinitable, B: _MathInput & ImplicitlyCopyable & Deinitable, D: _MathInput & ImplicitlyCopyable & Deinitable, //](a: A, b: B, x: D, *, context: _ContextOf[_Triple[A, B, D]] = _ContextOf[_Triple[A, B, D]]()) raises -> _Result[_Triple[A, B, D], A, B, D]:
    """Kummer's confluent hypergeometric function, like `scipy.special.hyp1f1`.

    Parameters:
        A: The type of `a`, inferred.
        B: The type of `b`, inferred.
        D: The type of `x`, inferred.

    Args:
        a: A batch or a scalar.
        b: A batch or a scalar.
        x: A batch or a scalar; at least one argument is a batch.
        context: The family's context; exact values need one.

    Returns:
        A batch of the broadcast shape.

    Raises:
        When the shapes do not broadcast, or as the scalar function does.
    """
    comptime assert not ((_Sparse[A] or _Sparse[B] or _Sparse[D]) and (_Batched[A] or _Batched[B] or _Batched[D])), (
        "hyp1f1 cannot mix SparseBatch and Batch operands. "
        "For small inputs, convert explicitly with to_dense(max_elements=...)."
    )
    return _real_ternary[_float_hyp1f1, _ball_hyp1f1](a, b, x, context)


def betainc[A: _MathInput & ImplicitlyCopyable & Deinitable, B: _MathInput & ImplicitlyCopyable & Deinitable, D: _MathInput & ImplicitlyCopyable & Deinitable, //](a: A, b: B, x: D, *, context: _ContextOf[_Triple[A, B, D]] = _ContextOf[_Triple[A, B, D]]()) raises -> _Result[_Triple[A, B, D], A, B, D]:
    """The regularized incomplete beta function, like `scipy.special.betainc`.

    Parameters:
        A: The type of `a`, inferred.
        B: The type of `b`, inferred.
        D: The type of `x`, inferred.

    Args:
        a: A batch or a scalar.
        b: A batch or a scalar.
        x: A batch or a scalar; at least one argument is a batch.
        context: The family's context; exact values need one.

    Returns:
        A batch of the broadcast shape.

    Raises:
        When the shapes do not broadcast, or as the scalar function does.
    """
    comptime assert not ((_Sparse[A] or _Sparse[B] or _Sparse[D]) and (_Batched[A] or _Batched[B] or _Batched[D])), (
        "betainc cannot mix SparseBatch and Batch operands. "
        "For small inputs, convert explicitly with to_dense(max_elements=...)."
    )
    return _real_ternary[_float_betainc, _ball_betainc](a, b, x, context)


def hyp2f1[A: _MathInput & ImplicitlyCopyable & Deinitable, B: _MathInput & ImplicitlyCopyable & Deinitable, D: _MathInput & ImplicitlyCopyable & Deinitable, E: _MathInput & ImplicitlyCopyable & Deinitable, //](a: A, b: B, c: D, x: E, *, context: _ContextOf[_Quadruple[A, B, D, E]] = _ContextOf[_Quadruple[A, B, D, E]]()) raises -> _Result[_Quadruple[A, B, D, E], A, B, D, E]:
    """The Gauss hypergeometric function, like `scipy.special.hyp2f1`.

    Parameters:
        A: The type of `a`, inferred.
        B: The type of `b`, inferred.
        D: The type of `c`, inferred.
        E: The type of `x`, inferred.

    Args:
        a: A batch or a scalar.
        b: A batch or a scalar.
        c: A batch or a scalar.
        x: A batch or a scalar; at least one argument is a batch.
        context: The family's context; exact values need one.

    Returns:
        A batch of the broadcast shape.

    Raises:
        When the shapes do not broadcast, or as the scalar function does.
    """
    comptime assert not ((_Sparse[A] or _Sparse[B] or _Sparse[D] or _Sparse[E]) and (_Batched[A] or _Batched[B] or _Batched[D] or _Batched[E])), (
        "hyp2f1 cannot mix SparseBatch and Batch operands. "
        "For small inputs, convert explicitly with to_dense(max_elements=...)."
    )
    return _real_quaternary[_float_hyp2f1, _ball_hyp2f1](a, b, c, x, context)


def comb[A: _MathInput & ImplicitlyCopyable & Deinitable, B: _MathInput & ImplicitlyCopyable & Deinitable, //](N: A, k: B, *, repetition: Bool = False) raises -> _Result[Integer, A, B]:
    """The number of ways to choose `k` of `N` things, exactly, like
    `scipy.special.comb` with `exact=True`; 0 when `k > N`, `N < 0` or `k < 0`.

    Parameters:
        A: The type of `N`, inferred.
        B: The type of `k`, inferred.

    Args:
        N: The numbers of things: Integers, a batch or a scalar.
        k: The numbers taken: Integers, a batch or a scalar; at least one
            argument is a batch.
        repetition: Whether a thing may be taken more than once.

    Returns:
        Integers, in a batch of the broadcast shape.

    Raises:
        When the shapes do not broadcast, or a count exceeds the addressable size.
    """
    comptime assert not ((_Sparse[A] or _Sparse[B]) and (_Batched[A] or _Batched[B])), (
        "comb cannot mix SparseBatch and Batch operands. "
        "For small inputs, convert explicitly with to_dense(max_elements=...)."
    )
    return _lift_comb(N, k, repetition=repetition)
