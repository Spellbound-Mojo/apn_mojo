"""Certified Gauss-Legendre panels with a shared real fallback."""

from apn_mojo import Ball, BallContext, Batch, ComplexBall, Integer, Rational, ball, vmap
from apn_mojo.calculus import IntegralResult, IntegralStop, integrate
from apn_mojo.calculus._evaluation import _Evaluator, _Work
from apn_mojo.calculus.integration import _Panel, _PanelRule, _RealRule, _Samples, _tighter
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


def _cell_bits(goal: Int, *, delay_grid: Bool = False) -> Int:
    # Delayed selection starts with eight spare cell bits. Arithmetic
    # keeps all 16 guard bits. Compare before adding to avoid overflow.
    var extra = 8 if delay_grid else 16
    if goal > table.max_bits - extra:
        return table.max_bits
    return table.select_bits(goal + extra)


enum Selection:
    """Compare root orders independently of the truncation coefficient."""
    case fixed
    case first
    case cost
    case tight_first
    case tight_cost
    case guarded

    def tight(self) -> Bool:
        return self == Self.tight_first or self == Self.tight_cost

    def compare(self) -> Bool:
        return self == Self.cost or self == Self.tight_cost or self == Self.guarded


@fieldwise_init
struct _Order(ImplicitlyCopyable):
    var n: Int
    var error: Rational
    var fits: Bool
    var log_rho: Int
    var selection: Selection

    def remainder(self) raises -> Rational:
        # Guarded selection screens with 50 and applies 5 only to the
        # analytic remainder. Never shrink rounding or cell uncertainty.
        return self.error / 10 if self.selection == Selection.guarded else self.error

    def can_delay(self, goal: Int, width: Int) raises -> Bool:
        # Estimate cell error from n terms of size h*M at width bits.
        # Keep the screening coefficient as a safety factor. Cancel
        # rho^(-2n) in error instead of reconstructing the scale.
        # This predicts cost only. The final radius includes every cell.
        var bits = goal + 2 * self.log_rho * self.n - width
        return self.error == 0 or (bits >= 0 and _narrow_enough(self.error * self.n, bits))


def _choose[certify: Certificate, log_rho: Int = 2](
    a: Rational, b: Rational, goal: Int, mut work: _Work, *, selection: Selection = .fixed,
) raises -> Optional[_Order]:
    if not work.available(table.first + 1):
        return None
    var h = (b - a) / 2
    var m = (a + b) / 2
    var c = work.context()
    # Enclose the ellipse with semiaxes (rho +/- 1/rho) / 2.
    comptime assert log_rho == 2 or log_rho == 3, "Expected rho = 4 or 8."
    comptime rho = 1 << log_rho
    comptime decay = 2 * log_rho
    var box = ComplexBall(
        Ball(m, h * (rho * rho + 1) / (2 * rho), precision=work.bits),
        Ball(0, h * (rho * rho - 1) / (2 * rho), precision=work.bits),
    )
    if not box.is_finite():
        return None
    work.calls += 1
    var proof = certify(box, context=c)
    if not proof:
        return None
    if proof.value() < 0:
        raise Error("An analytic magnitude bound must be nonnegative.")

    # Johansson (2018), section 2 uses 50. Trefethen (2008), Eq. 4.14
    # with n nodes gives 64*rho^2 / (15*(rho^2-1)). Check the integer
    # upper bound for every compiled ellipse. Both bounds include h.
    comptime assert 64 * rho * rho <= 5 * 15 * (rho * rho - 1)
    var scale = (5 if selection.tight() else 50) * h * proof.value()
    var n = table.first
    var error: Rational
    while True:
        if not work.available(n):
            return None
        error = scale / Rational(Integer(1) << (decay * n))
        var fits = error == 0 or _narrow_enough(error, goal)
        if fits or n == table.last:
            return _Order(n, error^, fits, log_rho, selection)
        n += table.stride


def _map_node[f: _Evaluator](x: Ball, /, *, context: Optional[BallContext]) raises -> Ball:
    # vmap accepts an optional context. The solver always passes one.
    return f(x, context=context.value())


@no_inline
def _mapped[f: _Evaluator](points: List[Ball], c: BallContext) raises -> Batch[Ball]:
    return vmap[_map_node[f]]()(Batch[Ball](points), context=c)


def _positions(
    k: Integer, denom: Integer, h: Rational, m: Rational, bits: Int, c: BallContext,
) raises -> Tuple[Ball, Ball]:
    var t = _cell(k, denom, bits)
    return (ball.fma(h, -t, m, context=c), ball.fma(h, t, m, context=c))


def _evaluate_order[f: _Evaluator, batch_nodes: Bool = False](
    a: Rational, b: Rational, order: _Order, mut cell_bits: Int, mut work: _Work,
    *, delay_grid: Bool = False,
) raises -> Optional[Ball]:
    var n = order.n
    if not work.available(n):
        return None
    var h = (b - a) / 2
    var m = (a + b) / 2
    var c = work.context()
    # The bound scale includes the width and magnitude of this panel.
    # A large scale can require a high order even at a modest absolute
    # goal. Promote before decoding, and keep the finer grid for the
    # remaining panels and retries. No callbacks need to be replayed.
    var required = max(2 * order.log_rho * n, work.bits)
    if required > cell_bits and cell_bits < table.max_bits and not (
        delay_grid and order.can_delay(work.bits - 16, cell_bits)
    ):
        cell_bits = table.select_bits(required)
    var denom = Integer(1) << cell_bits
    var total = Ball(0, precision=work.bits)
    var pairs = table.pairs(n, cell_bits)
    var mapped = Optional[Batch[Ball]]()
    comptime if batch_nodes:
        # The flat executor probes 16 elements sequentially. It can
        # replay one failure to raise it on the caller, so leave a spare
        # call even though a successful batch spends exactly n.
        if n > 16 and work.available(n + 1):
            var points = List[Ball](capacity=n)
            for pair in pairs:
                var x, y = _positions(pair[0], denom, h, m, work.bits, c)
                points.append(x^)
                points.append(y^)
            mapped = _mapped[f](points, c)
            work.calls += n
    for i in range(len(pairs)):
        var w = _cell(pairs[i][1], denom, work.bits)
        var left: Ball
        var right: Ball
        if mapped:
            left = mapped.value()[2 * i]
            right = mapped.value()[2 * i + 1]
        else:
            var x, y = _positions(pairs[i][0], denom, h, m, work.bits, c)
            left = work._evaluate[f](x)
            if not left.is_finite():
                return None
            right = work._evaluate[f](y)
        if not left.is_finite() or not right.is_finite():
            return None
        total = ball.fma(w, ball.add(left, right, context=c), total, context=c)
    var scaled = ball.multiply(h, total, context=c)
    if not scaled.is_finite():
        return None
    return ball.add_error(scaled, order.remainder())


def _worth_refining[smooth: Bool](real: Ball, order: _Order, depth: Int, work: _Work) raises -> Bool:
    if not work.available(order.n):
        return False
    if not real.is_finite():
        return True
    # Leave room for another full order on a sibling. Only the root
    # can improve the entire solve alone.
    var remaining = work.max_calls - work.calls
    if depth > 0 and remaining < 2 * order.n:
        return False
    # Give the real solver the benefit of the remaining budget. Estimate
    # how far uniform refinement might get before paying for more nodes.
    # Two range calls buy a split. With shared points, four Simpson
    # calls buy a split. Assume fifth-order decay of the summed radii
    # for a smoothly varying enclosure of the fourth derivative.
    var factor = Rational(1 + remaining // 2)
    comptime if smooth:
        factor = Rational(1 + remaining // 4) ** 5
    return real.radius() > order.error * factor


def _panel[f: _Evaluator, certify: Certificate](
    a: Rational, b: Rational, goal: Int, mut cell_bits: Int, mut work: _Work,
) raises -> Optional[Ball]:
    var order = _choose[certify](a, b, goal, work)
    if not order or not order.value().fits:
        return None
    return _evaluate_order[f](a, b, order.value(), cell_bits, work)


@fieldwise_init
struct _Preview(ImplicitlyCopyable):
    var lo: Rational
    var hi: Rational
    var depth: Int
    var order: _Order


struct _Progress:
    """Compare complete root enclosures after a sweep's worth of splits."""
    var checkpoint: Int
    var anchor: Optional[Ball]
    var tracked: Int
    var quiet: Int
    var pending: Optional[_Preview]

    def __init__(out self, tracked: Int):
        self.checkpoint = 0
        self.anchor = None
        self.tracked = tracked
        self.quiet = 0
        self.pending = None

    def stalled(mut self, area: Ball, leaves: Int, tracked: Int, patience: Int) raises -> Bool:
        if leaves < self.checkpoint:
            return False
        if tracked == self.tracked:
            self.quiet = 0
        elif self.anchor:
            var now = area.radius().to_rational_exact()
            var previous = self.anchor.value().radius().to_rational_exact()
            if now * 8 > previous * 7 and area.accuracy_bits() == self.anchor.value().accuracy_bits():
                self.quiet += 1
            else:
                self.quiet = 0
        self.checkpoint = leaves + min(leaves, Int.max - leaves)
        self.anchor = area
        self.tracked = tracked
        return self.quiet >= patience


struct _Adaptive[
    f: _Evaluator, fourth: _Evaluator, certify: Certificate, smooth: Bool, backoff: Bool,
    batch_nodes: Bool,
](_PanelRule):
    """Try a certified panel before the selected real fallback."""
    comptime Fallback = _RealRule[Self.f, Self.fourth, Self.smooth]
    comptime uses_points = Self.Fallback.uses_points
    var goal: Int
    var cell_bits: Int
    var promotions: Int
    var attempts: Int
    var accepted: Int
    var retained: Int
    var _keep_wider: Bool
    var _skip: Int
    var _spacing: Int
    var _progress: _Progress
    var _previous_hits: Int
    var patience: Int
    var _lookahead: Bool
    var previews: Int
    var _selection: Selection
    var _delay_grid: Bool
    var expansions: Int
    var upgrades: Int

    def __init__(
        out self, goal: Int, *, keep_wider: Bool = False, patience: Int = 0, lookahead: Bool = True,
        selection: Selection = .fixed, delay_grid: Bool = False,
    ):
        self.goal = goal
        # Start from the global goal and never demote during this solve.
        self.cell_bits = _cell_bits(goal, delay_grid=delay_grid)
        self._delay_grid = delay_grid
        self.promotions = 0
        self.attempts = 0
        self.accepted = 0
        self.retained = 0
        self._keep_wider = keep_wider
        self._skip = 0
        self._spacing = 0
        self._progress = _Progress(0)
        self._previous_hits = 0
        self.patience = patience
        self._lookahead = lookahead
        self.previews = 0
        self._selection = selection
        self.expansions = 0
        self.upgrades = 0

    def begin_precision(mut self):
        # Preserve cumulative statistics and grid promotion. A proof, an
        # unsuccessful probe or a plateau belongs to just one tree.
        self._previous_hits = self.retained + self.upgrades
        self._progress = _Progress(0)
        self._skip = 0
        self._spacing = 0

    def _select(
        mut self, lo: Rational, hi: Rational, depth: Int, mut work: _Work,
    ) raises -> Optional[_Order]:
        var local = self.goal + min(depth, Int.max - self.goal)
        var original = _choose[Self.certify](lo, hi, local, work, selection=self._selection)
        if self._selection == Selection.fixed or not original:
            return original
        ref first = original.value()
        # Only compare successful alternatives at the root. Below it
        # keep the original spending policy for difficult subintervals.
        if first.fits and (depth > 0 or not self._selection.compare() or first.n == table.first):
            return original
        # Reserve the original nodes and real fallback even if the new
        # proof is refused. One of the two proofs is already charged.
        var panel_cost = 2 + (4 if Self.smooth else 1) + first.n
        if not work.available(panel_cost - 1):
            return original
        if depth > 0:
            # Give subdivision a chance before spending on a larger box.
            # Allow one full split here and at each level along this path.
            var remaining = work.max_calls - work.calls
            if self.retained + self.upgrades == self._previous_hits or remaining // (2 * panel_cost) <= depth:
                return original
        # A fit must save at least one order step. Estimate the new
        # exponent at unchanged M, then require an independent proof.
        var target = first.n - table.stride if first.fits else first.n
        var gain = 6 * target - 4 * first.n
        if gain <= 0:
            return original
        var optimistic = first.error / Rational(Integer(1) << gain)
        if not _narrow_enough(optimistic, local):
            return original
        var before = work.calls
        var larger = _choose[Self.certify, 3](lo, hi, local, work, selection=self._selection)
        self.expansions += work.calls - before
        if larger and larger.value().fits and larger.value().n <= target:
            return larger
        return original

    def should_stop(mut self, area: Ball, next_panel: _Panel, leaves: Int, mut work: _Work) raises -> Bool:
        var tracked = self.retained + self.upgrades - self._previous_hits
        if self.patience <= 0 or not tracked or work.bits < self.goal + 16 or not next_panel.area.is_finite():
            return False
        if self._progress.pending or not self._progress.stalled(area, leaves, tracked, self.patience):
            return False
        # Large values can consume all guard bits. Near the working
        # precision, let the tree retry before declaring a plateau.
        if work.bits < work.limit and area.relative_accuracy_bits() >= work.bits - 16:
            var mid = area.midpoint()
            if not mid.is_zero() and mid.exponent() > work.bits - self.goal:
                return False
        if not self._lookahead:
            return True
        if not work.available(table.last + 1):
            return False
        # Probe one descendant near the middle of the most uncertain leaf.
        # Include a partially affordable level. Some children may need
        # fewer nodes or no quadrature at all. Count two panels per split.
        var remaining = work.max_calls - work.calls
        var growth = 2 + (remaining - 1) // leaves // (2 * (table.last + 1))
        var width = (next_panel.hi - next_panel.lo) / 2
        var lo = next_panel.lo + width
        var depth = next_panel.depth + 1
        while growth > 2:
            growth = (growth + 1) // 2
            width /= 2
            depth += 1
        var local = self.goal + min(depth, Int.max - self.goal)
        var before = work.calls
        # Look for a newly feasible small box. Repeating a successful
        # larger-box screen cannot detect a rounding floor in the nodes.
        var preview = _choose[Self.certify](lo, lo + width, local, work, selection=self._selection)
        self.previews += work.calls - before
        # A refused certificate says nothing about smaller boxes.
        if preview:
            if not preview.value().fits:
                return True
            self._progress.pending = _Preview(lo, lo + width, depth, preview.value())
        self._progress.quiet = 0
        return False

    def _order(
        mut self, lo: Rational, hi: Rational, depth: Int, mut work: _Work,
    ) raises -> Optional[_Order]:
        # A preview is valid only on its exact panel at this precision.
        # The tree never changes the goal and a retry clears pending.
        if self._progress.pending:
            ref p = self._progress.pending.value()
            if depth == p.depth and lo == p.lo and hi == p.hi:
                var saved = p.order
                self._progress.pending = None
                return saved
        var before = work.calls
        var order = self._select(lo, hi, depth, work)
        self.attempts += work.calls - before
        return order

    def _evaluate(
        mut self, lo: Rational, hi: Rational, order: _Order, mut work: _Work,
        *, root: Bool = False,
    ) raises -> Optional[Ball]:
        var before = self.cell_bits
        # Only a successful root screen at default working precision
        # may defer. Descendants and retries follow the usual promotion.
        var delay = self._delay_grid and root and work.bits == self.goal + 16
        var result = _evaluate_order[Self.f, Self.batch_nodes](lo, hi, order, self.cell_bits, work, delay_grid=delay)
        self.promotions += Int(self.cell_bits != before)
        return result

    def area(
        mut self, lo: Rational, hi: Rational, depth: Int, indices: Tuple[Int, Int, Int],
        mut samples: _Samples, mut work: _Work,
    ) raises -> Ball:
        var fallback = Self.Fallback()
        if self._skip:
            self._skip -= 1
        else:
            # Halve the truncation allowance at each split. The tree checks
            # the actual total radius, including node, weight and sum rounding.
            var order = self._order(lo, hi, depth, work)
            if order and order.value().fits:
                var bound = self._evaluate(lo, hi, order.value(), work, root=depth == 0)
                if bound and bound.value().is_finite():
                    self.accepted += 1
                    self.upgrades += Int(order.value().log_rho == 3)
                    self._spacing = 0
                    return bound.value()
            comptime if Self.backoff:
                # Probe the root and both children. After consecutive misses
                # grow the interval between probes until one succeeds.
                self._skip = max(0, self._spacing - 1)
                self._spacing = max(1, min(self._spacing, Int.max // 2) * 2)
            if self._keep_wider and order and not order.value().fits:
                # This panel missed its allowance. Secure the usual bound
                # first, then try to improve it without repeating the proof.
                var real = fallback.area(lo, hi, depth, indices, samples, work)
                if not _worth_refining[Self.smooth](real, order.value(), depth, work):
                    return real^
                var wider = self._evaluate(lo, hi, order.value(), work)
                if wider and _tighter(wider.value(), real):
                    self.retained += 1
                    self._spacing = 0
                    self._skip = 0
                    return wider.value()
                return real^
        return fallback.area(lo, hi, depth, indices, samples, work)


# Use the same two specializations as the public real integrator. In
# the range case the fourth slot is unused and point lookups compile out.
comptime Adaptive[
    f: _Evaluator, fourth: _Evaluator, certify: Certificate, backoff: Bool = True, batch_nodes: Bool = False,
] = _Adaptive[f, fourth, certify, True, backoff, batch_nodes]
comptime RangeAdaptive[f: _Evaluator, certify: Certificate, batch_nodes: Bool = False] = (
    _Adaptive[f, f, certify, False, True, batch_nodes]
)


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
    var cell_bits = _cell_bits(abs_bits)
    var bound = _panel[f, certify](a, b, abs_bits, cell_bits, work)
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
