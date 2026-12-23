"""Certified Gauss-Legendre panels with a shared real fallback."""

from apn_mojo import Ball, BallContext, Batch, ComplexBall, Integer, Rational, ball, vmap
from apn_mojo.calculus import IntegralResult, IntegralStop, integrate
from apn_mojo.calculus._evaluation import _Evaluator, _Work
from apn_mojo.calculus.integration import _AnalyticBound as Certificate, _Panel, _RealRule, _tighter
from apn_mojo.calculus._gauss import (
    _GaussPanel, _Order, _PairSource, _Probes, _ScalarPairs, _expand, _positions, _screen, _sum_pairs,
)
import _gauss_table as table


@fieldwise_init
struct Trial:
    var result: IntegralResult
    var order: Int  # zero when the single panel did not meet the goal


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


def _choose[certify: Certificate, log_rho: Int = 2](
    a: Rational, b: Rational, goal: Int, mut work: _Work, *, selection: Selection = .fixed,
) raises -> Optional[_Order]:
    return _screen[certify, log_rho, table.first, table.last, table.stride](
        a, b, goal, work, tight=selection.tight(), guarded=selection == Selection.guarded,
    )


def _map_node[f: _Evaluator](x: Ball, /, *, context: Optional[BallContext]) raises -> Ball:
    # vmap accepts an optional context. The solver always passes one.
    return f(x, context=context.value())


@no_inline
def _mapped[f: _Evaluator](points: List[Ball], c: BallContext) raises -> Batch[Ball]:
    return vmap[_map_node[f]]()(Batch[Ball](points), context=c)


@fieldwise_init
struct _MappedPairs(_PairSource):
    var values: Batch[Ball]

    def pair(
        self, i: Int, k: Integer, denom: Integer, h: Rational, m: Rational, mut work: _Work,
    ) raises -> Tuple[Ball, Ball]:
        return (self.values[2 * i], self.values[2 * i + 1])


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
    var pairs = table.pairs(n, cell_bits)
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
            var source = _MappedPairs(_mapped[f](points, c))
            work.calls += n
            return _sum_pairs(source, pairs, denom, h, m, order, work)
    return _sum_pairs(_ScalarPairs[f](), pairs, denom, h, m, order, work)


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
](_GaussPanel):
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
    var _probes: _Probes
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
        self._probes = _Probes()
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
        self._probes = _Probes()

    def _select(
        mut self, lo: Rational, hi: Rational, depth: Int, mut work: _Work,
    ) raises -> Optional[_Order]:
        var local = self.goal + min(depth, Int.max - self.goal)
        var original = _choose[Self.certify](lo, hi, local, work, selection=self._selection)
        if self._selection == Selection.fixed or not original:
            return original
        if original.value().fits and not self._selection.compare():
            return original
        var before = work.calls
        var other = _expand[Self.certify, Self.smooth, table.first, table.last, table.stride](
            lo, hi, local, depth, original.value(), self._probes.recent, work, tight=self._selection.tight(),
        )
        self.expansions += work.calls - before
        if other:
            return other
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

    def _probe(mut self) -> Bool:
        return self._probes.ready()

    def _missed(mut self):
        comptime if Self.backoff:
            self._probes.missed()

    def _accepted(mut self, order: _Order):
        self._probes.accepted(order)
        if order.fits:
            self.accepted += 1
            self.upgrades += Int(order.log_rho == 3)
        else:
            self.retained += 1

    def _retain(self) -> Bool:
        return self._keep_wider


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
