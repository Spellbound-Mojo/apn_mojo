"""Certified Gauss-Legendre panels with a shared real fallback."""

from apn_mojo import Ball, BallContext, ComplexBall, Integer, Rational, ball
from apn_mojo.calculus import IntegralResult, IntegralStop, integrate
from apn_mojo.calculus._evaluation import _Evaluator, _Work
from apn_mojo.calculus.integration import _PanelRule, _RealRule, _Samples, _tighter
from apn_mojo.calculus.roots import _narrow_enough
import _gauss_table as table


# A nonnegative M certifies an analytic extension of the real integrand
# to a neighborhood of the entire closed box and |f| <= M throughout.
# Return None if either obligation fails, including unresolved branch cuts.
comptime Certificate = def(ComplexBall, /, *, context: BallContext) raises thin -> Optional[Rational]


@fieldwise_init
struct Trial:
    var result: IntegralResult
    var order: Int  # zero when the single panel did not meet the goal


def _cell(k: Integer, denominator: Integer, bits: Int) raises -> Ball:
    # The generator proves that the value is in [k, k+1] / denominator.
    return Ball.from_interval(Rational(k, denominator), Rational(k + 1, denominator), precision=bits)


def _panel[f: _Evaluator, certify: Certificate](
    a: Rational, b: Rational, goal: Int, mut work: _Work,
) raises -> Optional[Ball]:
    if not work.available(table.first + 1):
        return None
    var h = (b - a) / 2
    var m = (a + b) / 2
    var c = work.context()
    # The Bernstein ellipse for rho=4 has semiaxes 17/8 and 15/8.
    var box = ComplexBall(
        Ball(m, h * 17 / 8, precision=work.bits),
        Ball(0, h * 15 / 8, precision=work.bits),
    )
    if not box.is_finite():
        return None
    work.calls += 1
    var proof = certify(box, context=c)
    if not proof:
        return None
    if proof.value() < 0:
        raise Error("An analytic magnitude bound must be nonnegative.")

    # Johansson (2018), section 2. Include the change of variables h.
    # This screens orders only. The final radius must also cover rounding.
    var scale = 50 * h * proof.value()
    var n = table.first
    var error: Rational
    while True:
        if n > table.last or not work.available(n):
            return None
        error = scale / Rational(Integer(1) << (4 * n))
        if error == 0 or _narrow_enough(error, goal):
            break
        n += table.stride

    var denom = Integer(1) << table.bits
    var total = Ball(0, precision=work.bits)
    for pair in table.pairs(n):
        var t = _cell(pair[0], denom, work.bits)
        var w = _cell(pair[1], denom, work.bits)
        var x = ball.fma(h, -t, m, context=c)
        var y = ball.fma(h, t, m, context=c)
        var left = work._evaluate[f](x)
        if not left.is_finite():
            return None
        var right = work._evaluate[f](y)
        if not right.is_finite():
            return None
        total = ball.fma(w, ball.add(left, right, context=c), total, context=c)
    var scaled = ball.multiply(h, total, context=c)
    if not scaled.is_finite():
        return None
    return ball.add_error(scaled, error)


struct _Adaptive[
    f: _Evaluator, fourth: _Evaluator, certify: Certificate, smooth: Bool, backoff: Bool,
](_PanelRule):
    """Try a certified panel before the selected real fallback."""
    comptime Fallback = _RealRule[Self.f, Self.fourth, Self.smooth]
    comptime uses_points = Self.Fallback.uses_points
    var goal: Int
    var attempts: Int
    var accepted: Int
    var _skip: Int
    var _spacing: Int

    def __init__(out self, goal: Int):
        self.goal = goal
        self.attempts = 0
        self.accepted = 0
        self._skip = 0
        self._spacing = 0

    def area(
        mut self, lo: Rational, hi: Rational, depth: Int, indices: Tuple[Int, Int, Int],
        mut samples: _Samples, mut work: _Work,
    ) raises -> Ball:
        if depth == 0:
            # A higher working precision may make the same box usable.
            self._skip = 0
            self._spacing = 0
        if self._skip:
            self._skip -= 1
        else:
            # Halve the truncation allowance at each split. The tree checks
            # the actual total radius, including node, weight and sum rounding.
            var local = self.goal + min(depth, Int.max - self.goal)
            var before = work.calls
            var bound = _panel[Self.f, Self.certify](lo, hi, local, work)
            self.attempts += Int(work.calls > before)
            if bound and bound.value().is_finite():
                self.accepted += 1
                self._spacing = 0
                return bound.value()
            comptime if Self.backoff:
                # Probe the root and both children. After consecutive misses
                # grow the interval between probes until one succeeds.
                self._skip = max(0, self._spacing - 1)
                self._spacing = max(1, min(self._spacing, Int.max // 2) * 2)
        var fallback = Self.Fallback()
        return fallback.area(lo, hi, depth, indices, samples, work)


# Use the same two specializations as the public real integrator. In
# the range case the fourth slot is unused and point lookups compile out.
comptime Adaptive[f: _Evaluator, fourth: _Evaluator, certify: Certificate, backoff: Bool = True] = (
    _Adaptive[f, fourth, certify, True, backoff]
)
comptime RangeAdaptive[f: _Evaluator, certify: Certificate] = _Adaptive[f, f, certify, False, True]


def attempt[f: _Evaluator, fourth: _Evaluator, certify: Certificate](
    a: Rational, b: Rational, *, abs_bits: Int, max_evaluations: Int,
    context: Optional[BallContext] = None,
) raises -> Trial:
    """Try one panel, then let the package handle subdivision and retries."""
    var work = _Work(abs_bits, max_evaluations, context)
    if a >= b:
        return Trial(integrate[f, fourth](
            a, b, abs_bits=abs_bits, max_evaluations=max_evaluations, context=context,
        ), 0)
    var bound = _panel[f, certify](a, b, abs_bits, work)
    if bound and bound.value().is_finite() and bound.value().accuracy_bits() >= abs_bits:
        return Trial(IntegralResult(
            _coverage=.bounded(bound.value()), _stop=.goal_met, _work=work,
        ), work.calls - 1)
    if not work.available():
        if bound and bound.value().is_finite():
            return Trial(IntegralResult(
                _coverage=.bounded(bound.value()), _stop=.evaluation_limit, _work=work,
            ), 0)
        return Trial(IntegralResult(_coverage=.gap((a, b)), _stop=.evaluation_limit, _work=work), 0)

    var fallback = integrate[f, fourth](
        a, b, abs_bits=abs_bits, max_evaluations=max_evaluations - work.calls, context=context,
    )
    fallback._calls += work.calls
    # Preserve a complete, wider Gauss enclosure if fallback was interrupted.
    if bound and bound.value().is_finite():
        var other = fallback.enclosure()
        if not other or _tighter(bound.value(), other.value()):
            fallback._coverage = .bounded(bound.value())
    return Trial(fallback^, 0)
