"""Round-once component sums through the existing sparse Float reduction."""

from ..float._reductions import (
    _DotSource,
    _DotFlags,
    _DotMetadata,
    _DotPlan,
    _dot_metadata,
    _dot_format,
    _FloatDotSource,
    _prepare_dot,
    _execute_dot,
    _dot_shape,
    _DotPart,
    _dot_part,
)
from ..float._batch_ops import _FloatOperand
from ..float._input import _FloatInput
from ..float._accumulator import _ExactAccumulator
from ..integer.value import Integer
from ..float._rounding import _RoundedBinary
from ..float.context import ArithmeticContext, FloatFormat
from ..float.value import Float
from ._format import _ComplexFormats
from .context import _ComplexContextArgument
from .status import ComplexStatus
from .value import Complex
from ._batch_ops import _ComplexOperand
from ._arithmetic import _special_product_symbols


def _dot_component(input: _ComplexOperand, imag: Bool) -> _FloatOperand:
    if input.components:
        ref pair = input.components.value()
        return _FloatOperand(
            pair.imag if imag else pair.real, None, None, input.length, False
        )
    return input.real.value()


def _dot_symbol(value: _DotMetadata, negate: Bool = False) -> _FloatInput:
    return _FloatInput(
        value.kind,
        value.negative != (negate and value.kind != 3),
        Integer(0),
        Integer(1),
        0,
    )


struct _ComplexDotSource(_DotSource):
    """One real product stream for mixed inputs, two for a Complex pair.

    For (a + ib)(c + id), the streams are ac, bd or ad, bc. The signs
    include conjugation. Classification and accumulation share the views.
    """

    var first: _FloatDotSource
    var second: Optional[_FloatDotSource]
    var imag: Bool
    var conjugate: Bool
    var negate_first: Bool

    def __init__(out self, left: _ComplexOperand, right: _ComplexOperand, imag: Bool, conjugate: Bool):
        self.imag = imag
        self.conjugate = conjugate
        self.negate_first = conjugate and imag and Bool(left.components) and not right.components
        self.first = _FloatDotSource(
            _dot_component(left, imag and not right.components), _dot_component(right, imag)
        )
        self.second = None
        if left.components and right.components:
            self.second = _FloatDotSource(_dot_component(left, True), _dot_component(right, not imag))

    def length(self) -> Int:
        return self.first.length()

    def format(
        self, index: Int, context: Optional[ArithmeticContext]
    ) raises -> FloatFormat:
        if context:
            return context.value().format()
        # The output format merges corresponding components, even though
        # the imaginary products cross them. Real operands serve both.
        if self.imag and self.second:
            return _dot_format(self.second.value().left, self.first.right, index, context)
        return self.first.format(index, context)

    @always_inline
    def _negate_second(self) -> Bool:
        # Subtract bd for dot, or bc for vdot.
        return self.conjugate == self.imag

    def classify(self, index: Int) -> _DotFlags:
        var flags = _DotFlags()
        var a = _dot_metadata(self.first.left, index)
        var r = _dot_metadata(self.first.right, index)
        if not self.second:
            flags.product(a, r, self.negate_first)
            return flags
        var b = _dot_metadata(self.second.value().left, index)
        var s = _dot_metadata(self.second.value().right, index)
        if a.kind >= 2 or b.kind >= 2 or r.kind >= 2 or s.kind >= 2:
            # Special-value multiplication needs c and d in their original order.
            var pair = _special_product_symbols(
                _dot_symbol(a), _dot_symbol(b, self.conjugate),
                _dot_symbol(s if self.imag else r), _dot_symbol(r if self.imag else s),
            )
            var symbol = pair[1] if self.imag else pair[0]
            flags.nan = symbol.kind == 3
            flags.invalid = symbol.invalid
            flags.positive_infinity = symbol.kind == 2 and not symbol.negative
            flags.negative_infinity = symbol.kind == 2 and symbol.negative
        else:
            flags.product(a, r)
            flags.product(b, s, self._negate_second())
        return flags

    def denominator(self, index: Int) raises -> Integer:
        return self.first.denominator(index)

    def part(self, start: Int, end: Int, context: Optional[ArithmeticContext]) raises -> _DotPart:
        return _dot_part(self, start, end, context)

    def accumulate_run(
        self, start: Int, end: Int, denominator: Integer, mut total: _ExactAccumulator
    ) raises:
        self.first.products(start, end, denominator, total, self.negate_first)
        if self.second:
            self.second.value().products(start, end, denominator, total, self._negate_second())


def _dot_complex(
    left: _ComplexOperand,
    right: _ComplexOperand,
    context: _ComplexContextArgument = _ComplexContextArgument(),
    *,
    conjugate: Bool = False,
    fail_after_element: Int = -1,
    fail_component: Int = 0,
    fail: Bool = False,
) raises -> Tuple[Complex, ComplexStatus]:
    var name = String("Complex vdot" if conjugate else "Complex dot")
    _dot_shape(left.length, right.length, name)
    var real_source = _ComplexDotSource(left, right, False, conjugate)
    var imag_source = _ComplexDotSource(left, right, True, conjugate)
    var real_context: Optional[ArithmeticContext] = None
    var imag_context: Optional[ArithmeticContext] = None
    if context:
        real_context = context.value().real()
        imag_context = context.value().imag()
    var real: _DotPlan
    var imag: _DotPlan
    try:
        real = _prepare_dot(real_source, real_context)
    except error:
        raise Error(String(name, " real component: ", error))
    try:
        imag = _prepare_dot(imag_source, imag_context)
    except error:
        raise Error(String(name, " imaginary component: ", error))
    _ = _ComplexFormats(real.target.format(), imag.target.format())
    var a: _RoundedBinary
    var b: _RoundedBinary
    try:
        a = _execute_dot(
            real_source,
            real,
            fail_after_element=fail_after_element if fail_component
            == 0 else -1,
            fail=fail and fail_component == 0,
        )
    except error:
        raise Error(String(name, " real component: ", error))
    try:
        b = _execute_dot(
            imag_source,
            imag,
            fail_after_element=fail_after_element if fail_component
            == 1 else -1,
            fail=fail and fail_component == 1,
        )
    except error:
        raise Error(String(name, " imaginary component: ", error))
    return (
        Complex(_real=Float(_rounded=a), _imag=Float(_rounded=b)),
        ComplexStatus._make(a.status, b.status),
    )
