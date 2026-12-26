"""Complex balls as sets: containment, overlap, hulls, and the certain
rounding of both parts."""

from ..float.value import Float
from ..float.context import ArithmeticContext
from ..float._rounding import _finish_round
from ..complex.value import Complex
from ..complex.context import ComplexContext
from ..ball.value import Ball
from ..ball.sets import contains_ball as _contains_ball, contains_zero as _contains_zero, overlaps as _overlaps
from ..ball.sets import hull as _hull, intersection as _intersection
from ..ball._certified import _certify
from .value import ComplexBall


def contains(ball: ComplexBall, value: ComplexBall) raises -> Bool:
    """Whether `ball`'s rectangle contains `value`'s.

    An exact point is a complex ball too: `ComplexBall(z)` of a Complex or an
    ExactComplex.

    Args:
        ball: The containing ball.
        value: The contained ball.

    Returns:
        True when both parts contain the other's.

    Raises:
        Only on a checked size error.

    Examples:
        ```mojo
        from apn_mojo import Ball, ComplexBall, Rational, complex_ball

        var box = ComplexBall(Ball(1, Rational(1, 2)), Ball(4, Rational(1, 2)))
        print(complex_ball.contains(box, ComplexBall(1, 4)))  # => True
        ```
    """
    return _contains_ball(ball.real(), value.real()) and _contains_ball(ball.imag(), value.imag())


def contains_zero(ball: ComplexBall) raises -> Bool:
    """Whether the rectangle contains 0.

    Args:
        ball: Complex rectangle to check for zero.

    Returns:
        True when both parts contain 0.

    Raises:
        Only on a checked size error.

    Examples:
        ```mojo
        from apn_mojo import Ball, ComplexBall, Rational, complex_ball

        var near_zero = ComplexBall(Ball(0, Rational(1, 4)), Ball(0, Rational(1, 4)))
        print(complex_ball.contains_zero(near_zero))  # => True
        ```
    """
    return _contains_zero(ball.real()) and _contains_zero(ball.imag())


def overlaps(a: ComplexBall, b: ComplexBall) raises -> Bool:
    """Whether two rectangles share a point.

    Args:
        a: The first ball.
        b: The second ball.

    Returns:
        True when both pairs of parts overlap.

    Raises:
        Only on a checked size error.

    Examples:
        ```mojo
        from apn_mojo import Ball, ComplexBall, Rational, complex_ball

        var a = ComplexBall(Ball(0, Rational(1)), Ball(0, Rational(1)))
        var b = ComplexBall(Ball(1, Rational(1)), Ball(1, Rational(1)))
        print(complex_ball.overlaps(a, b))  # => True
        ```
    """
    return _overlaps(a.real(), b.real()) and _overlaps(a.imag(), b.imag())


def hull(a: ComplexBall, b: ComplexBall) raises -> ComplexBall:
    """The smallest axis-aligned rectangle enclosing both inputs.

    Args:
        a: The first ball.
        b: The second ball.

    Returns:
        The hull, part by part.

    Raises:
        Only on a checked size error.

    Examples:
        ```mojo
        from apn_mojo import ComplexBall, complex_ball

        var h = complex_ball.hull(ComplexBall(1, 2), ComplexBall(3, 4))
        print(complex_ball.contains(h, ComplexBall(2, 3)))  # => True
        ```
    """
    return ComplexBall(_real=_hull(a.real(), b.real()), _imag=_hull(a.imag(), b.imag()))


def intersection(a: ComplexBall, b: ComplexBall) raises -> Optional[ComplexBall]:
    """The least complex ball containing the common points, if any.

    Args:
        a: The first ball.
        b: The second ball.

    Returns:
        The intersection, part by part, or None when the rectangles are
        disjoint.

    Raises:
        Only on a checked size error.

    Examples:
        ```mojo
        from apn_mojo import Ball, ComplexBall, Rational, complex_ball

        var a = ComplexBall(Ball(0, Rational(1)), Ball(0, Rational(1)))
        var b = ComplexBall(Ball(1, Rational(1)), Ball(1, Rational(1)))
        print(Bool(complex_ball.intersection(a, b)))  # => True
        ```
    """
    var re = _intersection(a.real(), b.real())
    var im = _intersection(a.imag(), b.imag())
    if not re or not im:
        return None
    return ComplexBall(_real=re.take(), _imag=im.take())


def to_complex_if_certain(ball: ComplexBall, *, context: Optional[ComplexContext] = None) raises -> Optional[Complex]:
    """The Complex that every point of the rectangle rounds to, when there is
    one: each part rounded in its own context.

    Args:
        ball: Complex rectangle to certify into a single rounded `Complex`.
        context: The component formats, rounding modes and traps; by default
            each part's midpoint format, rounded to nearest-even.

    Returns:
        The Complex, or None when either part's ends round differently.

    Raises:
        On a trapped condition of either part.

    Examples:
        ```mojo
        from apn_mojo import ArithmeticContext, BallContext, ComplexBall, ComplexContext, FloatFormat, complex_ball

        var root = complex_ball.sqrt(ComplexBall(3, 4), context=BallContext(128))
        var ctx = ComplexContext(ArithmeticContext(format=FloatFormat.binary64()))
        print(complex_ball.to_complex_if_certain(root, context=ctx).value())  # => Complex(2.0, 1.0)
        ```
    """
    var real_target = context.value().real() if context else ArithmeticContext(format=ball.real()._midpoint.format())
    var imag_target = context.value().imag() if context else ArithmeticContext(format=ball.imag()._midpoint.format())
    var re = _certify(ball.real(), real_target)
    var im = _certify(ball.imag(), imag_target)
    if not re or not im:
        return None
    return Complex(_real=Float(_rounded=_finish_round(re.take(), real_target, False)), _imag=Float(_rounded=_finish_round(im.take(), imag_target, False)))
