"""Adaptive integration of real functions with certified interval bounds."""

from std.bit import pop_count
from ..ball.context import BallContext
from ..ball.value import Ball
from ..ball.math import add, fma, multiply
from ..complex_ball.value import ComplexBall
from ..rational.value import Rational
from ._evaluation import _Evaluator, _Work


comptime _AnalyticBound = def(ComplexBall, /, *, context: BallContext) raises thin -> Optional[Rational]


enum IntegralStop:
    """Why integration stopped.

    Examples:
        ```mojo
        from apn_mojo import Ball, BallContext, calculus

        def f(x: Ball, *, context: BallContext) raises -> Ball:
            return x * x

        var res = calculus.integrate[f](0, 1, abs_bits=8, max_evaluations=256)
        print(res.stop() == calculus.IntegralStop.goal_met)  # => True
        ```
    """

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

    Examples:
        ```mojo
        from apn_mojo import Ball, BallContext, Rational, ball, calculus

        def f(x: Ball, *, context: BallContext) raises -> Ball:
            return x * x

        var res = calculus.integrate[f](0, 1, abs_bits=8, max_evaluations=256)
        print(ball.contains(res.enclosure().value(), Rational(1, 3)))  # => True
        ```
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


@fieldwise_init
struct _SamplePage(Movable):
    """One bit per slot, with values packed in increasing slot order."""

    var present: UInt64
    var values: List[Ball]


struct _Samples:
    """Point values for one integrand and one working precision.

    Slots 0 and 1 are the input endpoints. Slot i + 2 holds panel i's
    split point, either an initial breakpoint or an adaptive midpoint.
    Both children can reuse it even if other exact points round to it.
    Range fallbacks can leave whole pages empty.
    """
    comptime page_size = 64
    var pages: List[_SamplePage]

    def __init__(out self):
        self.pages = List[_SamplePage]()

    @staticmethod
    def location(index: Int) -> Tuple[Int, UInt64]:
        return (index // Self.page_size, UInt64(1) << UInt64(index % Self.page_size))

    def missing(self, index: Int) -> Bool:
        var page, bit = Self.location(index)
        return page >= len(self.pages) or not (self.pages[page].present & bit)

    def point[f: _Evaluator](mut self, index: Int, q: Rational, mut work: _Work) raises -> Ball:
        var page, bit = Self.location(index)
        while len(self.pages) <= page:
            self.pages.append(_SamplePage(0, List[Ball]()))
        ref block = self.pages[page]
        var rank = Int(pop_count(block.present & (bit - 1)))
        if not (block.present & bit):
            # A range fallback can leave an endpoint unsampled until a
            # descendant needs it. Insertion moves at most 63 other values.
            var value = work.point[f](q)
            if rank == len(block.values):
                block.values.append(value^)
            else:
                block.values.insert(rank, value^)
            # A nonfinite value is still a completed evaluation.
            block.present |= bit
        return block.values[rank]


def _simpson[f: _Evaluator, fourth: _Evaluator](
    lo: Rational, hi: Rational, indices: Tuple[Int, Int, Int], mut samples: _Samples, mut work: _Work,
) raises -> Optional[Ball]:
    var left, _, right = indices
    # A new panel needs its derivative and its own midpoint. Either
    # endpoint can be absent if an earlier panel used the range rule.
    var needed = 2 + Int(samples.missing(left)) + Int(samples.missing(right))
    if not work.available(needed):
        return None
    var d4 = work.interval[fourth](lo, hi)
    return _simpson_bound[f](lo, hi, indices, samples, work, d4)


def _simpson_bound[f: _Evaluator](
    lo: Rational, hi: Rational, indices: Tuple[Int, Int, Int], mut samples: _Samples, mut work: _Work,
    d4: Ball,
) raises -> Optional[Ball]:
    var left, center, right = indices
    if not d4.is_finite():
        return None
    var a = samples.point[f](left, lo, work)
    if not a.is_finite():
        return None
    var m = samples.point[f](center, (lo + hi) / 2, work)
    if not m.is_finite():
        return None
    var b = samples.point[f](right, hi, work)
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


trait _PanelRule:
    """Bound one entire panel. The tree owns the sample cache and budget."""
    comptime uses_points: Bool

    def begin_precision(mut self):
        """Start a new tree, including when cuts replace the root evaluation."""
        pass

    def set_partition_width(mut self, width: Optional[Rational]):
        """Supply the total width while seeding cuts. Clear it before adaptive splits."""
        pass

    def initial_reserve(self) -> Int:
        """Preferred calls per untouched piece when the budget permits."""
        return 1

    def gap_reserve(self, depth: Int) -> Int:
        """Calls to protect if splitting a gap leaves a child unresolved."""
        return 0

    def should_stop(mut self, area: Ball, next_panel: _Panel, leaves: Int, mut work: _Work) raises -> Bool:
        """Allow a monitored solve to return its best cover between splits."""
        return False

    def on_goal(mut self, nodes: List[_Panel]):
        """Inspect the final tree once after a nonempty solve reaches its goal."""
        pass

    def area(
        mut self, lo: Rational, hi: Rational, depth: Int, indices: Tuple[Int, Int, Int],
        mut samples: _Samples, mut work: _Work,
    ) raises -> Ball:
        """Spend at least one available call. A nonfinite result leaves a gap."""
        ...

    def area_with_reserve(
        mut self, lo: Rational, hi: Rational, depth: Int, indices: Tuple[Int, Int, Int],
        mut samples: _Samples, mut work: _Work, reserve: Int,
    ) raises -> Ball:
        """Keep calls for later panels while allowing this panel to make progress."""
        if not reserve or not work.available():
            return self.area(lo, hi, depth, indices, samples, work)
        var cap = work.max_calls
        work.max_calls = max(work.calls + 1, cap - reserve)
        var area = self.area(lo, hi, depth, indices, samples, work)
        work.max_calls = cap
        return area^


def _range_bound(lo: Rational, hi: Rational, image: Ball, work: _Work) raises -> Ball:
    if not image.is_finite():
        return image
    return multiply(hi - lo, image, context=work.context())


@fieldwise_init
struct _RealRule[f: _Evaluator, fourth: _Evaluator, smooth: Bool](_PanelRule, Defaultable):
    comptime uses_points = Self.smooth

    def area(
        mut self, lo: Rational, hi: Rational, depth: Int, indices: Tuple[Int, Int, Int],
        mut samples: _Samples, mut work: _Work,
    ) raises -> Ball:
        comptime if Self.smooth:
            var bound = _simpson[Self.f, Self.fourth](lo, hi, indices, samples, work)
            if bound:
                return bound.value()
        if not work.available():
            return Ball.indeterminate()
        var image = work.interval[Self.f](lo, hi)
        return _range_bound(lo, hi, image, work)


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
        return right.area.is_finite() or left.hi - left.lo >= right.hi - right.lo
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


def _combine(mut nodes: List[_Panel], i: Int, context: BallContext) raises:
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


def _update(mut nodes: List[_Panel], start: Int, context: BallContext) raises:
    # The same path updates both the sum and the priority of the next
    # split. Never subtract an old uncertain panel from a running sum.
    var i = start
    while True:
        _combine(nodes, i, context)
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


def _initial_cover[R: _PanelRule](
    a: Rational, b: Rational, mut rule: R, mut samples: _Samples, mut work: _Work,
) raises -> List[_Panel]:
    var initial = rule.area(a, b, 0, (0, 2, 1), samples, work)
    var nodes = List[_Panel]()
    nodes.append(_Panel(a, b, initial^, 0, 0, 0, 0))
    return nodes^


def _endpoint_slot(nodes: List[_Panel], panel: Int, left: Bool) -> Int:
    # A left child inherits the parent's left endpoint and a right
    # child inherits its right endpoint. The other end is the parent's
    # split point. Follow the inherited end up to its original slot.
    var i = panel
    while i != 0:
        var parent = nodes[i].parent
        var left_child = nodes[parent].left == i
        if left_child != left:
            return parent + 2
        i = parent
    return Int(not left)


def _children(mut nodes: List[_Panel], i: Int, cut: Rational, var left: Ball, var right: Ball):
    var index = len(nodes)
    var depth = nodes[i].depth + 1
    var lo = nodes[i].lo
    var hi = nodes[i].hi
    nodes[i].left = index
    nodes.append(_Panel(lo, cut, left^, depth, i, 0, index))
    nodes.append(_Panel(cut, hi, right^, depth, i, 0, index + 1))


def _partition[R: _PanelRule](
    a: Rational, b: Rational, cuts: List[Rational], mut rule: R, mut samples: _Samples, mut work: _Work,
) raises -> List[_Panel]:
    """Seed one balanced tree, evaluating only pieces between consecutive cuts."""
    if len(cuts) == 0:
        return _initial_cover(a, b, rule, samples, work)

    var nodes = List[_Panel]()
    nodes.append(_Panel(a, b, Ball.indeterminate(), 0, 0, 0, 0))
    rule.set_partition_width(b - a)
    var cost = rule.initial_reserve()
    # Each stack entry owns a half-open range of cut indices. Visit leaves
    # from left to right so an exhausted budget has a deterministic gap.
    var pending: List[Tuple[Int, Int, Int]] = [(0, 0, len(cuts))]
    while len(pending) > 0:
        var i, start, stop = pending.pop()
        if start < stop:
            var middle = start + (stop - start) // 2
            var index = len(nodes)
            _children(nodes, i, cuts[middle], Ball.indeterminate(), Ball.indeterminate())
            pending.append((index + 1, middle + 1, stop))
            pending.append((index, start, middle))
        elif work.available():
            var left = 0
            var right = 1
            comptime if R.uses_points:
                left = _endpoint_slot(nodes, i, True)
                right = _endpoint_slot(nodes, i, False)
            # Protect each initial fallback if all remaining pieces,
            # including this one, can afford it. Otherwise allow a range
            # call per later piece where possible. Divide before multiplying.
            var later = len(cuts) - start
            var reserve = later
            if cost > 1 and (work.max_calls - work.calls) // cost > later:
                reserve = cost * later
            var area = rule.area_with_reserve(
                nodes[i].lo, nodes[i].hi, nodes[i].depth, (left, i + 2, right), samples, work, reserve,
            )
            nodes[i].area = area^
    rule.set_partition_width(None)
    # A parent always precedes its children. Combine once per internal
    # node, including gaps, before global refinement resumes.
    var context = work.context()
    for i in range(len(nodes) - 1, -1, -1):
        if nodes[i].left:
            _combine(nodes, i, context)
    return nodes^


def _split[R: _PanelRule](
    mut nodes: List[_Panel], mut rule: R, mut samples: _Samples, mut work: _Work,
    *, need_cover: Bool = False,
) raises:
    var i = nodes[0].candidate
    var lo = nodes[i].lo
    var hi = nodes[i].hi
    var depth = nodes[i].depth + 1
    var mid = (lo + hi) / 2
    var index = len(nodes)
    var lo_slot = 0
    var hi_slot = 1
    comptime if R.uses_points:
        lo_slot = _endpoint_slot(nodes, i, True)
        hi_slot = _endpoint_slot(nodes, i, False)
    var shared = i + 2
    var first = index + 2
    # Give the right child one call if possible. Protect further splits
    # only after the left child has actually failed to provide a bound.
    var reserve = rule.gap_reserve(depth) if need_cover else 0
    var left = rule.area_with_reserve(
        lo, mid, depth, (lo_slot, first, shared), samples, work, Int(reserve > 0),
    )
    var right = rule.area_with_reserve(
        mid, hi, depth, (shared, first + 1, hi_slot), samples, work, 0 if left.is_finite() else reserve,
    )
    _children(nodes, i, mid, left^, right^)
    _update(nodes, i, work.context())


def _integrate[R: _PanelRule](
    mut rule: R, a: Rational, b: Rational, goal: Int, max_evaluations: Int, context: Optional[BallContext],
    breakpoints: List[Rational] = List[Rational](),
) raises -> IntegralResult:
    var work = _Work(goal, max_evaluations, context)
    var best = Ball.indeterminate()
    return _refine[R, False](rule, a, b, goal, work, best, breakpoints).value()


def _refine[R: _PanelRule, monitor: Bool](
    mut rule: R, a: Rational, b: Rational, goal: Int, mut work: _Work, mut best: Ball,
    breakpoints: List[Rational] = List[Rational](),
) raises -> Optional[IntegralResult]:
    """None means a private monitor stopped with a complete bound in best."""
    if a > b:
        raise Error("Choose ordered endpoints for integrate.")
    var lower = a
    for point in breakpoints:
        if point <= lower or point >= b:
            raise Error("Choose strictly increasing breakpoints inside the integration interval.")
        lower = point
    if a == b:
        return IntegralResult(_coverage=.bounded(Ball(0)), _stop=.goal_met, _work=work)

    while True:
        # Rebuild the cover at a new precision so no low-precision samples
        # or sums can limit the retry. Keep the last complete certificate.
        rule.begin_precision()
        var samples = _Samples()
        var nodes = _partition(a, b, breakpoints, rule, samples, work)
        var splits_before_retry = max(2, len(breakpoints) + 1)
        while True:
            if _tighter(nodes[0].area, best):
                best = nodes[0].area
            if best.is_finite() and best.accuracy_bits() >= goal:
                rule.on_goal(nodes)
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
            comptime if monitor:
                if nodes[0].area.is_finite() and rule.should_stop(
                    nodes[0].area, nodes[nodes[0].candidate], len(nodes) // 2 + 1, work,
                ):
                    return None
            var previous = nodes[0].area
            _split(nodes, rule, samples, work, need_cover=not best.is_finite())
            # Allow at least one sweep's worth of splits without improvement.
            # An incomplete cover needs spatial subdivision first.
            if not nodes[0].area.is_finite() or _tighter(nodes[0].area, previous):
                splits_before_retry = len(nodes) // 2 + 1
            else:
                splits_before_retry -= 1


def integrate[f: _Evaluator](
    a: Rational, b: Rational, *, abs_bits: Int, max_evaluations: Int,
    context: Optional[BallContext] = None, breakpoints: List[Rational] = List[Rational](),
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
        breakpoints: Strictly increasing exact points inside `(a, b)`.
            All pieces share one evaluation budget and radius goal.

    Returns:
        An IntegralResult with a complete bound or the first missing
        interval, the stopping reason and the work used.

    Raises:
        For invalid endpoints, breakpoints, goals or budgets, checked arithmetic failures
        or errors raised by the callback.

    Examples:
        ```mojo
        from apn_mojo import Ball, BallContext, Rational, ball, calculus

        def f(x: Ball, *, context: BallContext) raises -> Ball:
            return ball.exp(x, context=context)

        var res = calculus.integrate[f, f](0, 1, abs_bits=30, max_evaluations=64)
        print(res.stop() == calculus.IntegralStop.goal_met)  # => True
        ```
    """
    var rule = _RealRule[f, f, False]()
    return _integrate(rule, a, b, abs_bits, max_evaluations, context, breakpoints)


def integrate[f: _Evaluator, fourth: _Evaluator](
    a: Rational, b: Rational, *, abs_bits: Int, max_evaluations: Int,
    context: Optional[BallContext] = None, breakpoints: List[Rational] = List[Rational](),
) raises -> IntegralResult:
    """Use Simpson's rule with a signed fourth-derivative remainder.

    The function must have four continuous derivatives on each closed
    piece, allowing one-sided derivatives at its ends. Adjacent pieces
    must agree on the function value at their shared endpoint.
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
        breakpoints: Strictly increasing exact points inside `(a, b)`.
            All pieces share one evaluation budget and radius goal.

    Returns:
        An IntegralResult retaining the best complete bound found.

    Raises:
        For invalid arguments, checked arithmetic failures or callback errors.
    """
    var rule = _RealRule[f, fourth, True]()
    return _integrate(rule, a, b, abs_bits, max_evaluations, context, breakpoints)


def integrate[f: _Evaluator, *, analytic_bound: _AnalyticBound](
    a: Rational, b: Rational, *, abs_bits: Int, max_evaluations: Int,
    context: Optional[BallContext] = None, breakpoints: List[Rational] = List[Rational](),
) raises -> IntegralResult:
    """Try certified Gauss quadrature with a range fallback.

    The integrand must be integrable on the closed interval.
    Each analytic bound certifies an extension of the same function
    to a neighborhood of the entire closed complex rectangle supplied.
    A finite complex evaluation alone does not prove analyticity.

    An unavailable proof or a nonfinite node triggers real fallback
    if the remaining budget permits it. A failed last node can leave
    a gap. The complete integral enclosure determines success.

    Parameters:
        f: A pure Ball callback enclosing the integrand on its argument.
        analytic_bound: A pure callback taking a ComplexBall and keyword
            `context: BallContext`. Return an `Optional[Rational]` containing
            a nonnegative upper bound on the modulus throughout the box
            if analyticity is certified. Return None on uncertainty.

    Args:
        a: Exact left endpoint.
        b: Exact right endpoint, at least `a`.
        abs_bits: Nonnegative absolute radius goal for the whole integral.
        max_evaluations: Positive limit counting all callbacks, including
            refused proofs, node evaluations and retries.
        context: Starting and maximum precision as for the range rule.
        breakpoints: Strictly increasing exact cuts inside `(a, b)`.

    Returns:
        An IntegralResult retaining the best complete bound or the first gap.

    Raises:
        For invalid arguments, negative bounds, checked arithmetic failures
        or callback errors.
    """
    from ._gauss import _Gauss
    var rule = _Gauss[f, f, analytic_bound, False](abs_bits)
    return _integrate(rule, a, b, abs_bits, max_evaluations, context, breakpoints)


def integrate[f: _Evaluator, fourth: _Evaluator, *, analytic_bound: _AnalyticBound](
    a: Rational, b: Rational, *, abs_bits: Int, max_evaluations: Int,
    context: Optional[BallContext] = None, breakpoints: List[Rational] = List[Rational](),
) raises -> IntegralResult:
    """Try certified Gauss quadrature with Simpson and range fallbacks.

    The integrand must have four continuous derivatives on each closed
    piece, with one-sided derivatives at its endpoints. Adjacent pieces
    must agree on their shared value.
    Each analytic bound certifies an extension of the same function
    to a neighborhood of the entire closed complex rectangle supplied.
    A finite complex evaluation alone does not prove analyticity.

    An unavailable proof or a nonfinite node triggers real fallback
    if the remaining budget permits it. A failed last node can leave
    a gap. The complete integral enclosure determines success.

    Parameters:
        f: A pure Ball callback enclosing the integrand on its argument.
        fourth: A Ball callback enclosing the fourth derivative on the
            entire argument ball, including one-sided limits.
        analytic_bound: A pure callback taking a ComplexBall and keyword
            `context: BallContext`. Return an `Optional[Rational]` containing
            a nonnegative upper bound on the modulus throughout the box
            if analyticity is certified. Return None on uncertainty.

    Args:
        a: Exact left endpoint.
        b: Exact right endpoint, at least `a`.
        abs_bits: Nonnegative absolute radius goal for the whole integral.
        max_evaluations: Positive limit counting all callbacks, including
            refused proofs, node evaluations and retries.
        context: Starting and maximum precision as for the range rule.
        breakpoints: Strictly increasing exact cuts inside `(a, b)`.

    Returns:
        An IntegralResult retaining the best complete bound or the first gap.

    Raises:
        For invalid arguments, negative bounds, checked arithmetic failures
        or callback errors.
    """
    from ._gauss import _Gauss
    var rule = _Gauss[f, fourth, analytic_bound, True](abs_bits)
    return _integrate(rule, a, b, abs_bits, max_evaluations, context, breakpoints)
