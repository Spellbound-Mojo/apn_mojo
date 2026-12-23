"""Count all solver callbacks and keep exact coordinates until evaluation."""

from ..ball.context import BallContext, _ball_budget
from ..ball.value import Ball
from ..rational.value import Rational


comptime _Evaluator = def(Ball, /, *, context: BallContext) raises thin -> Ball


def _narrow_enough(width: Rational, bits: Int) raises -> Bool:
    # Compare n * 2**bits <= d without allocating a goal-sized integer for
    # a huge width request. Shift only if the product has the size of d.
    var n = width.numerator()
    var d = width.denominator()
    var gap = d.magnitude_bit_length() - n.magnitude_bit_length()
    if gap != bits:
        return gap > bits
    return (n << bits) <= d


struct _Work:
    """One budget per solve, including retries and derivative evaluations."""

    var bits: Int
    var limit: Int
    var calls: Int
    var max_calls: Int

    def __init__(out self, goal: Int, max_evaluations: Int, context: Optional[BallContext]) raises:
        if goal < 0 or goal > Int.max - 16:
            raise Error("Choose a nonnegative bit goal with room for 16 guard bits.")
        if max_evaluations < 1:
            raise Error("Choose a positive max_evaluations.")
        var bits = max(32, goal + 16)
        if context:
            if context.value().precision():
                bits = context.value().precision().value()
            elif context.value().max_precision():
                bits = min(bits, context.value().max_precision().value())
        if bits > Int.max // 8:
            raise Error("Working precision is too large for the solver budget.")
        var limit = _ball_budget(context, bits)
        if bits > limit:
            raise Error("Working precision exceeds max_precision.")
        self.bits = bits
        self.limit = limit
        self.calls = 0
        self.max_calls = max_evaluations

    def available(self, count: Int = 1) -> Bool:
        return count <= self.max_calls - self.calls

    def context(self) raises -> BallContext:
        return BallContext(self.bits, max_precision=self.limit)

    def increase(mut self) -> Bool:
        # Only advance immediately before a retry. Thus bits records the
        # highest precision actually requested, even at a call limit.
        if not self.available() or self.bits == self.limit:
            return False
        self.bits += min(self.bits, self.limit - self.bits)
        return True

    def _evaluate[f: _Evaluator](mut self, x: Ball) raises -> Ball:
        if not self.available():
            raise Error("Internal solver error. No callback evaluations remain.")
        self.calls += 1
        return f(x, context=self.context())

    def point[f: _Evaluator](mut self, q: Rational) raises -> Ball:
        return self._evaluate[f](Ball(q, precision=self.bits))

    def interval[f: _Evaluator](mut self, lo: Rational, hi: Rational) raises -> Ball:
        return self._evaluate[f](Ball.from_interval(lo, hi, precision=self.bits))
