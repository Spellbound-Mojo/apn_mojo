"""One real root of a continuous function, with exact bracket endpoints."""

from ..ball.context import BallContext
from ..ball.math import divide, subtract
from ..ball.value import Ball
from ..integer.value import Integer
from ..rational.value import Rational
from ._evaluation import _Evaluator, _Work, _narrow_enough


enum RootEvidence:
    """What the solver proved about the original interval.

    Examples:
        ```mojo
        from apn_mojo import Ball, BallContext, calculus

        def f(x: Ball, *, context: BallContext) raises -> Ball:
            return x * x - 2

        var res = calculus.bracket_root[f](1, 2, width_bits=12, max_evaluations=64)
        print(res.evidence() == calculus.RootEvidence.bracket)  # => True
        ```
    """

    case point
    """The function is exactly zero at the returned coordinate."""
    case bracket
    """Strict opposite signs prove at least one root between the returned endpoints."""
    case excluded
    """A finite range enclosure excludes zero everywhere on the input."""
    case unresolved
    """The search established neither existence nor absence."""


enum RootStop:
    """Why the root search stopped.

    Examples:
        ```mojo
        from apn_mojo import Ball, BallContext, calculus

        def f(x: Ball, *, context: BallContext) raises -> Ball:
            return x * x - 2

        var res = calculus.bracket_root[f](1, 2, width_bits=12, max_evaluations=64)
        print(res.stop() == calculus.RootStop.goal_met)  # => True
        ```
    """

    case goal_met
    """An exact root or a bracket within the requested width was found."""
    case excluded
    """The range excludes zero."""
    case no_bracket
    """The endpoints have the same strict sign. Interior roots remain possible."""
    case domain_unresolved
    """The callback could not enclose the full input in a finite ball."""
    case evaluation_limit
    """The next callback would exceed the evaluation budget."""
    case precision_limit
    """An inconclusive sign would require more than the allowed precision."""


struct RootResult(ImplicitlyCopyable):
    """A real root certificate, the stopping reason and the work used.

    Check `evidence()` before using `bounds()`. A search can establish
    existence before it meets the width goal. Only `unique_on_input()`
    certifies that the original interval contains exactly one root.

    Examples:
        ```mojo
        from apn_mojo import Ball, BallContext, calculus

        def f(x: Ball, *, context: BallContext) raises -> Ball:
            return x * x - 2

        var res = calculus.bracket_root[f](1, 2, width_bits=8, max_evaluations=64)
        var pair = res.bounds().value()
        print(pair[0] <= pair[1], res.stop() == calculus.RootStop.goal_met)  # => True True
        ```
    """

    var _bounds: Optional[Tuple[Rational, Rational]]
    var _stop: RootStop
    var _unique: Bool
    var _calls: Int
    var _bits: Int

    def __init__(
        out self, *, _work: _Work, _stop: RootStop,
        _bounds: Optional[Tuple[Rational, Rational]] = None,
    ):
        self._bounds = _bounds
        self._stop = _stop
        self._unique = False
        self._calls = _work.calls
        self._bits = _work.bits

    def evidence(self) -> RootEvidence:
        """Classify the proof independently of the width goal.

        Returns:
            A point, a bracket, exclusion or an unresolved search.
        """
        if self._bounds:
            ref pair = self._bounds.value()
            return RootEvidence.point if pair[0] == pair[1] else RootEvidence.bracket
        return RootEvidence.excluded if self._stop == RootStop.excluded else RootEvidence.unresolved

    def bounds(self) -> Optional[Tuple[Rational, Rational]]:
        """Get the exact coordinates when a root was proved.

        Returns:
            The closed bracket, equal endpoints for an exact root, or None
            when the result carries no existence proof.
        """
        return self._bounds

    def stop(self) -> RootStop:
        """Read the termination condition.

        Returns:
            The reason refinement ended, including an exhausted budget.
        """
        return self._stop

    def unique_on_input(self) -> Bool:
        """Check whether exactly one root was proved on the original interval.

        Returns:
            True for a root on a singleton input or a root with a strict
            derivative sign over the input. False leaves uniqueness unproved.
        """
        return self._unique

    def evaluations(self) -> Int:
        """Count callback invocations.

        Returns:
            All calls including the range guard, retries and any derivative call.
        """
        return self._calls

    def precision(self) -> Int:
        """Read the largest requested working precision.

        Returns:
            The maximum midpoint precision passed to a callback, in bits.
        """
        return self._bits


enum _Sign:
    case negative
    case positive
    case zero
    case unknown


def _sign(y: Ball) raises -> _Sign:
    if not y.is_finite():
        return .unknown
    if y.certainly_positive():
        return .positive
    if y.certainly_negative():
        return .negative
    if y.is_exact() and y.midpoint().is_zero():
        return .zero
    return .unknown


def _strict(y: Ball) raises -> Bool:
    var sign = _sign(y)
    return sign == _Sign.negative or sign == _Sign.positive


def _limit(work: _Work) -> RootStop:
    return RootStop.precision_limit if work.available() else RootStop.evaluation_limit


@fieldwise_init
struct _Bracket(ImplicitlyCopyable):
    """Either strict opposite signs or an exact point after a successful cut."""

    var lo: Rational
    var hi: Rational
    var left_sign: _Sign

    def cut(mut self, q: Rational, sign: _Sign) -> Bool:
        if sign == _Sign.unknown:
            return False
        if sign == _Sign.zero:
            self.lo = q
            self.hi = q
        elif sign == self.left_sign:
            self.lo = q
        else:
            self.hi = q
        return True

    def confirm[f: _Evaluator](mut self, q: Rational, mut work: _Work) raises:
        # An earlier sign check may already have cut past this point.
        if self.lo < q and q < self.hi and work.available():
            _ = self.cut(q, _sign(work.point[f](q)))

    def newton[f: _Evaluator, derivative: _Evaluator](
        mut self, mut work: _Work, bits: Int, mut slope: Ball,
    ) raises:
        # Only sign checks change self. The local Newton interval can be
        # discarded on any failure without weakening the certificate.
        var lo = self.lo
        var hi = self.hi
        var context = work.context()
        while True:
            var mid = (lo + hi) / 2
            var y = work.point[f](mid)
            _ = self.cut(mid, _sign(y))
            if self.lo == self.hi or not y.is_finite() or not work.available():
                return

            # The slope encloses f' on the interval BEFORE the midpoint cut.
            var image = subtract(
                Ball(mid, precision=work.bits), divide(y, slope, context=context), context=context,
            )
            if not image.is_finite():
                return
            var width = hi - lo
            var left = image.lower_rational()
            var right = image.upper_rational()
            if left > lo:
                lo = left
            if right < hi:
                hi = right
            if self.lo > lo:
                lo = self.lo
            if self.hi < hi:
                hi = self.hi
            if lo > hi:
                return
            if lo == hi:
                self.confirm[f](lo, work)
                return
            var contracted = hi - lo
            if _narrow_enough(contracted, bits + 1):
                # Leave room for decisive signs. The nonzero width check
                # above bounds this allocation even with a huge bit goal.
                var pad = Rational(1, Integer(1) << (bits + 2))
                self.confirm[f](lo - pad, work)
                self.confirm[f](hi + pad, work)
                return
            # A single bisection already halves a decisive bracket.
            if contracted * 2 >= width or not work.available(2):
                return
            slope = work.interval[derivative](lo, hi)
            if not _strict(slope):
                return

    def refine[f: _Evaluator](mut self, mut work: _Work, bits: Int) raises -> RootStop:
        var same_mid = False
        while self.lo != self.hi and not _narrow_enough(self.hi - self.lo, bits):
            if not work.available():
                return .evaluation_limit
            var mid = (self.lo + self.hi) / 2
            if not same_mid:
                if self.cut(mid, _sign(work.point[f](mid))):
                    continue
                # Recover a low starting precision promptly. At the default
                # precision try spatial refinement before adding more bits.
                if work.bits < bits + 16 and work.increase():
                    if self.cut(mid, _sign(work.point[f](mid))):
                        continue

            # An exact root can remain ambiguous forever at a non-dyadic
            # midpoint. Try both quarters without discarding either side
            # on an inconclusive sample. Keep a valid cut even on the last call.
            if not work.available():
                return .evaluation_limit
            var left = (self.lo + mid) / 2
            var right = (mid + self.hi) / 2
            same_mid = False
            var changed = self.cut(left, _sign(work.point[f](left)))
            if self.hi <= left or not work.available():
                continue
            if self.cut(right, _sign(work.point[f](right))):
                # A symmetric cut preserves the exact midpoint and its
                # inconclusive sign at this precision.
                same_mid = changed and self.hi == right
                continue
            if changed:
                continue
            if not work.increase():
                return _limit(work)
        return .goal_met


union _Start:
    case done(RootResult)
    case bracket(_Bracket)


def _start[f: _Evaluator](a: Rational, b: Rational, mut work: _Work) raises -> _Start:
    if a > b:
        raise Error("Choose ordered endpoints for bracket_root.")
    if a == b:
        while True:
            var sign = _sign(work.point[f](a))
            if sign == _Sign.zero:
                var result = RootResult(_work=work, _stop=.goal_met, _bounds=(a, a))
                result._unique = True
                return .done(result^)
            if sign != _Sign.unknown:
                return .done(RootResult(_work=work, _stop=.excluded))
            if not work.increase():
                return .done(RootResult(_work=work, _stop=_limit(work)))

    var full = work.interval[f](a, b)
    if not full.is_finite():
        return .done(RootResult(_work=work, _stop=.domain_unresolved))
    var range_sign = _sign(full)
    if range_sign == _Sign.zero:
        return .done(RootResult(_work=work, _stop=.goal_met, _bounds=(a, a)))
    if range_sign != _Sign.unknown:
        return .done(RootResult(_work=work, _stop=.excluded))

    # Check both endpoints before retrying either. A root at one endpoint
    # can be exact even if the other endpoint never gives a decisive sign.
    var left = _Sign.unknown
    var right = _Sign.unknown
    while True:
        if left == _Sign.unknown and work.available():
            left = _sign(work.point[f](a))
            if left == _Sign.zero:
                return .done(RootResult(_work=work, _stop=.goal_met, _bounds=(a, a)))
        if right == _Sign.unknown and work.available():
            right = _sign(work.point[f](b))
            if right == _Sign.zero:
                return .done(RootResult(_work=work, _stop=.goal_met, _bounds=(b, b)))
        if left != _Sign.unknown and right != _Sign.unknown:
            break
        if not work.increase():
            return .done(RootResult(_work=work, _stop=_limit(work)))
    if left == right:
        return .done(RootResult(_work=work, _stop=.no_bracket))

    return .bracket(_Bracket(a, b, left))


def _search[f: _Evaluator, derivative: _Evaluator, check: Bool](
    a: Rational, b: Rational, bits: Int, mut work: _Work, newton: Bool,
) raises -> RootResult:
    var result: RootResult
    var checked = False
    var unique = False
    match _start[f](a, b, work):
        case .done(done):
            result = done
        case .bracket(initial):
            var bracket = initial
            comptime if check:
                if newton and work.available(2) and not _narrow_enough(b - a, bits):
                    var slope = work.interval[derivative](a, b)
                    checked = True
                    unique = _strict(slope)
                    if unique:
                        bracket.newton[f, derivative](work, bits, slope)
            var stop = bracket.refine[f](work, bits)
            result = RootResult(_work=work, _stop=stop, _bounds=(bracket.lo, bracket.hi))
    comptime if check:
        if result._bounds and a != b:
            if not checked and work.available():
                unique = _strict(work.interval[derivative](a, b))
            result._unique = unique
            result._calls = work.calls
    return result^


def bracket_root[f: _Evaluator](
    a: Rational, b: Rational, *, width_bits: Int, max_evaluations: Int,
    context: Optional[BallContext] = None,
) raises -> RootResult:
    """Enclose one zero of a continuous real function by exact bisection.

    The callback must enclose the same function everywhere on its input
    ball, including any rounding beyond the endpoints. Return an indeterminate
    ball when the domain cannot be enclosed. A finite range guard alone
    cannot establish continuity. Equal endpoint signs can miss an even root.

    Parameters:
        f: A pure function taking a Ball and keyword `context: BallContext`
            and returning a Ball.

    Args:
        a: Exact left endpoint, including an Integer or integer literal.
        b: Exact right endpoint, at least `a`.
        width_bits: Nonnegative absolute width goal in bits. A bracket
            meets the goal at width at most `2**(-width_bits)`.
        max_evaluations: Positive call limit shared by all evaluations.
        context: Starting precision and maximum precision. The default
            starts at `max(32, width_bits + 16)` bits, capped by an explicit
            limit. Retries double up to that limit or the default
            `max(8*p, p + 4096)` for starting precision `p`.

    Returns:
        A RootResult retaining any proved bracket even if a limit was reached.

    Raises:
        For invalid endpoints, goals or budgets, checked arithmetic failures
        or errors raised by the callback.

    Examples:
        ```mojo
        from apn_mojo import Ball, BallContext, calculus

        def f(x: Ball, *, context: BallContext) raises -> Ball:
            return x * x - 2

        var res = calculus.bracket_root[f](1, 2, width_bits=12, max_evaluations=64)
        var pair = res.bounds().value()
        print(pair[0], pair[1])  # => 181/128 5793/4096
        ```
    """
    var work = _Work(width_bits, max_evaluations, context)
    return _search[f, f, False](a, b, width_bits, work, False)


def bracket_root[f: _Evaluator, derivative: _Evaluator](
    a: Rational, b: Rational, *, width_bits: Int, max_evaluations: Int,
    context: Optional[BallContext] = None, newton: Bool = False,
) raises -> RootResult:
    """Check uniqueness on the original interval and optionally use interval Newton.

    By default, bisection runs first and at most one remaining call checks
    the derivative. With `newton=True`, a strict derivative sign over the
    input permits interval Newton steps. The solver retains signed endpoints
    and falls back to bisection if a step fails to contract or loses its
    derivative bound.

    Parameters:
        f: A continuous real function enclosed by a Ball callback.
        derivative: A Ball callback enclosing the derivative everywhere on
            the input. The function must be differentiable in the interior.

    Args:
        a: Exact left endpoint.
        b: Exact right endpoint, at least `a`.
        width_bits: Nonnegative absolute width goal in bits.
        max_evaluations: Positive limit shared by function and derivative calls.
        context: Starting and maximum precision as for the basic search.
        newton: Try interval Newton refinement using the supplied derivative.

    Returns:
        A RootResult with uniqueness proved for a singleton root or when
        the derivative has a strict sign on the input and a root exists.

    Raises:
        For invalid arguments, checked arithmetic failures or callback errors.
    """
    var work = _Work(width_bits, max_evaluations, context)
    return _search[f, derivative, True](a, b, width_bits, work, newton)
