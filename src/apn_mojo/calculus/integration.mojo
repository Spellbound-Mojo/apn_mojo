"""Adaptive integration of real functions with certified interval bounds."""

from ..ball.context import BallContext
from ..ball.value import Ball
from ..ball.math import add, fma, multiply
from ..rational.value import Rational
from ._evaluation import _Evaluator, _Work


enum IntegralStop:
    """Why integration stopped."""

    case goal_met
    """The complete enclosure meets the requested absolute radius."""
    case evaluation_limit
    """The budget has no callback calls left."""
    case precision_limit
    """Refinement stalled and the next precision would exceed the cap."""


union _Coverage(ImplicitlyCopyable):
    case bounded(Ball)
    case gap(Tuple[Rational, Rational])


struct IntegralResult(ImplicitlyCopyable):
    """A bound on the whole integral or an interval still missing a bound.

    A finite enclosure remains valid after a budget limit. Check `stop()`
    before relying on the requested accuracy.
    """

    var _coverage: _Coverage
    var _stop: IntegralStop
    var _calls: Int
    var _bits: Int

    def __init__(out self, *, _coverage: _Coverage, _stop: IntegralStop, _work: _Work):
        self._coverage = _coverage
        self._stop = _stop
        self._calls = _work.calls
        self._bits = _work.bits if _work.calls else 0

    def enclosure(self) -> Optional[Ball]:
        """Get the tightest complete bound found.

        Returns:
            A finite ball enclosing the entire integral, or None if the
            search could not cover the whole interval.
        """
        match self._coverage:
            case .bounded(value):
                return value
            case .gap(_):
                return None

    def unresolved_panel(self) -> Optional[Tuple[Rational, Rational]]:
        """Locate the first gap in the cover.

        Returns:
            The leftmost unresolved panel as exact endpoints, or None if
            the result includes a complete enclosure.
        """
        match self._coverage:
            case .bounded(_):
                return None
            case .gap(bounds):
                return bounds

    def stop(self) -> IntegralStop:
        """Read the termination condition.

        Returns:
            Whether the goal was met or which budget stopped refinement.
        """
        return self._stop

    def evaluations(self) -> Int:
        """Count the work spent on this integral.

        Returns:
            The number of callback calls, including derivative bounds,
            failed enclosures and retries. Reused samples cost no calls.
        """
        return self._calls

    def precision(self) -> Int:
        """Read the largest requested working precision.

        Returns:
            The maximum midpoint precision passed to a callback in bits,
            or zero for an empty interval.
        """
        return self._bits


def _sample[f: _Evaluator](
    q: Rational, mut samples: Dict[Rational, Ball], mut work: _Work,
) raises -> Ball:
    # Each table belongs to one function at one working precision.
    if q not in samples:
        samples[q] = work.point[f](q)
    return samples[q]


def _simpson[f: _Evaluator, fourth: _Evaluator](
    lo: Rational, hi: Rational, mut samples: Dict[Rational, Ball], mut work: _Work,
) raises -> Optional[Ball]:
    var mid = (lo + hi) / 2
    # Reserve the derivative and any point evaluations missing from the cache.
    var needed = 1 + Int(lo not in samples) + Int(mid not in samples) + Int(hi not in samples)
    if not work.available(needed):
        return None
    var d4 = work.interval[fourth](lo, hi)
    if not d4.is_finite():
        return None
    var a = _sample[f](lo, samples, work)
    if not a.is_finite():
        return None
    var m = _sample[f](mid, samples, work)
    if not m.is_finite():
        return None
    var b = _sample[f](hi, samples, work)
    if not b.is_finite():
        return None

    var context = work.context()
    var width = hi - lo
    var ends = add(a, b, context=context)
    var weighted = fma(4, m, ends, context=context)
    var estimate = multiply(width / 6, weighted, context=context)
    # Simpson's signed remainder for the full panel width.
    var square = width * width
    return fma(-(square * square * width / 2880), d4, estimate, context=context)


def _area[f: _Evaluator, fourth: _Evaluator, smooth: Bool](
    lo: Rational, hi: Rational, mut samples: Dict[Rational, Ball], mut work: _Work,
) raises -> Ball:
    """A nonfinite result marks a panel needing subdivision."""
    comptime if smooth:
        var bound = _simpson[f, fourth](lo, hi, samples, work)
        if bound:
            return bound.value()
    if not work.available():
        return Ball.indeterminate()
    var image = work.interval[f](lo, hi)
    if not image.is_finite():
        return image
    return multiply(hi - lo, image, context=work.context())


@fieldwise_init
struct _Panel(ImplicitlyCopyable):
    """The best integral and the next leaf to split in this subtree."""

    var lo: Rational
    var hi: Rational
    var area: Ball
    var depth: Int
    var parent: Int
    # Siblings are adjacent. Index zero is the root, never a child.
    var left: Int
    var candidate: Int


def _prefer(left: _Panel, right: _Panel) raises -> Bool:
    """Missing panels first by width, then largest radius, with ties to the left."""
    if not left.area.is_finite():
        return right.area.is_finite() or left.depth <= right.depth
    return right.area.is_finite() and left.area.radius() >= right.area.radius()


def _tighter(value: Ball, old: Ball) raises -> Bool:
    return value.is_finite() and (not old.is_finite() or value.radius() < old.radius())


def _retry_precision(nodes: List[_Panel], work: _Work, goal: Int) -> Bool:
    """Distinguish a rounding floor from a broad, slowly varying range."""
    ref next_area = nodes[nodes[0].candidate].area
    if not next_area.is_finite():
        return False
    # A range can span the same extrema through several bisections. Keep
    # splitting unless the total or dominant leaf is within a few bits of
    # its working precision, or a low initial precision can still be raised.
    var threshold = max(1, work.bits - 4)
    return (
        nodes[0].area.relative_accuracy_bits() >= threshold
        or next_area.relative_accuracy_bits() >= threshold
        or (work.bits < goal + 16 and work.bits < work.limit)
    )


def _update(mut nodes: List[_Panel], start: Int, context: BallContext) raises:
    # The same path updates both the sum and the priority of the next
    # split. Never subtract an old uncertain panel from a running sum.
    var i = start
    while True:
        var left = nodes[i].left
        var right = left + 1
        var first = nodes[left].candidate
        var second = nodes[right].candidate
        var chosen = first if _prefer(nodes[first], nodes[second]) else second
        nodes[i].candidate = chosen
        if nodes[left].area.is_finite() and nodes[right].area.is_finite():
            var total = add(nodes[left].area, nodes[right].area, context=context)
            if _tighter(total, nodes[i].area):
                nodes[i].area = total^
        if i == 0:
            return
        i = nodes[i].parent


def _gap(nodes: List[_Panel]) -> Tuple[Rational, Rational]:
    # Called only if the root has no complete enclosure.
    var i = 0
    while nodes[i].left:
        var left = nodes[i].left
        i = left + Int(nodes[left].area.is_finite())
    return (nodes[i].lo, nodes[i].hi)


def _split[f: _Evaluator, fourth: _Evaluator, smooth: Bool](
    mut nodes: List[_Panel], mut samples: Dict[Rational, Ball], mut work: _Work,
) raises:
    var i = nodes[0].candidate
    var lo = nodes[i].lo
    var hi = nodes[i].hi
    var depth = nodes[i].depth + 1
    var mid = (lo + hi) / 2
    var left = _area[f, fourth, smooth](lo, mid, samples, work)
    var right = _area[f, fourth, smooth](mid, hi, samples, work)
    var index = len(nodes)
    nodes[i].left = index
    nodes.append(_Panel(lo, mid, left^, depth, i, 0, index))
    nodes.append(_Panel(mid, hi, right^, depth, i, 0, index + 1))
    _update(nodes, i, work.context())


def _integrate[f: _Evaluator, fourth: _Evaluator, smooth: Bool](
    a: Rational, b: Rational, goal: Int, max_evaluations: Int, context: Optional[BallContext],
) raises -> IntegralResult:
    var work = _Work(goal, max_evaluations, context)
    if a > b:
        raise Error("Choose ordered endpoints for integrate.")
    if a == b:
        return IntegralResult(_coverage=.bounded(Ball(0)), _stop=.goal_met, _work=work)

    var best = Ball.indeterminate()
    while True:
        # Rebuild the cover at a new precision so no low-precision samples
        # or sums can limit the retry. Keep the last complete certificate.
        var samples = Dict[Rational, Ball]()
        var initial = _area[f, fourth, smooth](a, b, samples, work)
        var nodes = List[_Panel]()
        nodes.append(_Panel(a, b, initial^, 0, 0, 0, 0))
        var splits_before_retry = 2
        while True:
            if _tighter(nodes[0].area, best):
                best = nodes[0].area
            if best.is_finite() and best.accuracy_bits() >= goal:
                return IntegralResult(_coverage=.bounded(best), _stop=.goal_met, _work=work)
            if not work.available():
                if best.is_finite():
                    return IntegralResult(_coverage=.bounded(best), _stop=.evaluation_limit, _work=work)
                return IntegralResult(_coverage=.gap(_gap(nodes)), _stop=.evaluation_limit, _work=work)
            if splits_before_retry == 0:
                if _retry_precision(nodes, work, goal):
                    if not work.increase():
                        return IntegralResult(_coverage=.bounded(best), _stop=.precision_limit, _work=work)
                    break
                splits_before_retry = len(nodes) // 2 + 1
            var previous = nodes[0].area
            _split[f, fourth, smooth](nodes, samples, work)
            # Allow at least one sweep's worth of splits without improvement.
            # An incomplete cover needs spatial subdivision first.
            if not nodes[0].area.is_finite() or _tighter(nodes[0].area, previous):
                splits_before_retry = len(nodes) // 2 + 1
            else:
                splits_before_retry -= 1


def integrate[f: _Evaluator](
    a: Rational, b: Rational, *, abs_bits: Int, max_evaluations: Int,
    context: Optional[BallContext] = None,
) raises -> IntegralResult:
    """Enclose a real integral by adaptively subdividing the interval.

    The function must be integrable on the closed interval. Each callback
    must enclose its values everywhere on the argument ball. Return an
    indeterminate ball if the domain cannot be enclosed. The range rule
    multiplies each panel's exact width by its function enclosure.

    Parameters:
        f: A pure function taking a Ball and keyword `context: BallContext`
            and returning a Ball.

    Args:
        a: Exact left endpoint, including an Integer or integer literal.
        b: Exact right endpoint, at least `a`. Equal endpoints give exact
            zero without calling the function.
        abs_bits: Nonnegative goal in bits. Success requires an absolute
            radius of at most `2**(-abs_bits)` on the whole integral.
        max_evaluations: Positive limit on all callback calls.
        context: Starting and maximum midpoint precision. The initial
            default is `max(32, abs_bits + 16)` bits, capped by any explicit
            limit. If refinement stalls, precision doubles up to that
            limit or the default `max(8*p, p + 4096)` for starting bits `p`.

    Returns:
        An IntegralResult with a complete bound or the first missing
        interval, the stopping reason and the work used.

    Raises:
        For invalid endpoints, goals or budgets, checked arithmetic failures
        or errors raised by the callback.
    """
    return _integrate[f, f, False](a, b, abs_bits, max_evaluations, context)


def integrate[f: _Evaluator, fourth: _Evaluator](
    a: Rational, b: Rational, *, abs_bits: Int, max_evaluations: Int,
    context: Optional[BallContext] = None,
) raises -> IntegralResult:
    """Use Simpson's rule with a signed fourth-derivative remainder.

    The function must have four continuous derivatives on the interval.
    The solver reuses shared point samples at the same precision. It tries
    the range rule if a required enclosure is nonfinite or too few calls
    remain for a full Simpson panel.

    Parameters:
        f: A pure Ball callback enclosing the integrand.
        fourth: A Ball callback bounding the fourth derivative over the
            entire argument ball, with the same signature as `f`.

    Args:
        a: Exact left endpoint.
        b: Exact right endpoint, at least `a`.
        abs_bits: Nonnegative absolute radius goal in bits.
        max_evaluations: Positive limit counting both callbacks.
        context: Starting and maximum precision as for the range rule.

    Returns:
        An IntegralResult retaining the best complete bound found.

    Raises:
        For invalid arguments, checked arithmetic failures or callback errors.
    """
    return _integrate[f, fourth, True](a, b, abs_bits, max_evaluations, context)
