"""Certified Gauss-Legendre panels on the real integrator's adaptive tree."""

from ..ball.context import BallContext
from ..ball.math import add, add_error, fma, multiply
from ..ball.value import Ball
from ..complex_ball.value import ComplexBall
from ..integer.value import Integer
from ..rational.value import Rational
from ._evaluation import _Evaluator, _Work, _narrow_enough
from .integration import _AnalyticBound, _PanelRule, _RealRule, _Samples, _range_bound, _simpson_bound, _tighter
from . import _gauss_table as table


def _cell(k: Integer, denominator: Integer, bits: Int) raises -> Ball:
    # The generator proves that the value is in [k, k+1] / denominator.
    return Ball.from_interval(Rational(k, denominator), Rational(k + 1, denominator), precision=bits)


@fieldwise_init
struct _Order(ImplicitlyCopyable):
    var n: Int
    var error: Rational
    var fits: Bool
    var log_rho: Int
    var guarded: Bool
    var recovered: Bool

    def remainder(self) raises -> Rational:
        # Guarded selection screens with 50 and applies 5 only to the
        # analytic remainder. Never shrink rounding or cell uncertainty.
        return self.error / 10 if self.guarded else self.error

    def can_delay(self, goal: Int, width: Int) raises -> Bool:
        # Estimate cell error from n terms of size h*M at width bits.
        # Keep the screening coefficient as a safety factor. Cancel
        # rho^(-2n) in error instead of reconstructing the scale.
        # This predicts cost only. The final radius includes every cell.
        var bits = goal + 2 * self.log_rho * self.n - width
        return self.error == 0 or (bits >= 0 and _narrow_enough(self.error * self.n, bits))


def _fits(error: Rational, goal: Int, discount: Optional[Rational]) raises -> Bool:
    if error == 0 or _narrow_enough(error, goal):
        return True
    if discount:
        return _narrow_enough(error * discount.value(), goal)
    return False


def _screen[
    certify: _AnalyticBound, log_rho: Int, first: Int, last: Int, stride: Int,
](
    a: Rational, b: Rational, goal: Int, mut work: _Work, *, tight: Bool = False, guarded: Bool = True,
    try_smaller: Bool = False, discount: Optional[Rational] = None,
) raises -> Optional[_Order]:
    if not work.available(first + 1):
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
    var scale = (5 if tight and not guarded else 50) * h * proof.value()
    var n = first
    var error: Rational
    while True:
        if not work.available(n):
            comptime if log_rho == 2:
                if try_smaller and work.available(first + 2):
                    # This root would go straight to real fallback. Allow a
                    # new proof only with room for one range call afterwards,
                    # even if the last node fails. An affordable first order
                    # never enters this branch and can still spend every call.
                    var room = work.max_calls - work.calls - 2
                    var target = first + (room - first) // stride * stride
                    # The first bound only predicts cost. Require an
                    # independent proof on the larger rectangle.
                    var estimate = scale / Rational(Integer(1) << (6 * target))
                    if _narrow_enough(estimate, goal):
                        var other = _screen[certify, 3, first, last, stride](
                            a, b, goal, work, tight=tight, guarded=guarded,
                        )
                        if other and other.value().fits and other.value().n <= target:
                            other.value().recovered = True
                            return other
            return None
        error = scale / Rational(Integer(1) << (decay * n))
        # An order enabled only by the width allowance must leave a
        # range call if its last node fails. Preserve existing exact fits.
        var fits = _fits(error, goal, discount if work.available(n + 1) else None)
        if fits or n == last:
            return _Order(n, error^, fits, log_rho, guarded, False)
        n += stride


def _expand[
    certify: _AnalyticBound, smooth: Bool, first: Int, last: Int, stride: Int,
](
    a: Rational, b: Rational, goal: Int, depth: Int, original: _Order, recent: Bool,
    mut work: _Work, *, tight: Bool = False, discount: Optional[Rational] = None,
) raises -> Optional[_Order]:
    """Probe a larger ellipse only when the first candidate remains affordable."""
    if original.fits and (depth > 0 or original.n == first):
        return None
    var cost = 2 + (4 if smooth else 1) + original.n
    if not work.available(cost - 1):
        return None
    if depth > 0 and (not recent or (work.max_calls - work.calls) // (2 * cost) <= depth):
        return None
    var target = original.n - stride if original.fits else original.n
    var gain = 6 * target - 4 * original.n
    if gain <= 0 or not _fits(original.error / Rational(Integer(1) << gain), goal, discount):
        return None
    var other = _screen[certify, 3, first, last, stride](
        a, b, goal, work, tight=tight, guarded=original.guarded, discount=discount,
    )
    if other and other.value().fits and other.value().n <= target:
        return other
    return None


def _positions(
    k: Integer, denom: Integer, h: Rational, m: Rational, bits: Int, c: BallContext,
) raises -> Tuple[Ball, Ball]:
    var t = _cell(k, denom, bits)
    return (fma(h, -t, m, context=c), fma(h, t, m, context=c))


trait _PairSource:
    def pair(
        self, i: Int, k: Integer, denom: Integer, h: Rational, m: Rational, mut work: _Work,
    ) raises -> Tuple[Ball, Ball]: ...


@fieldwise_init
struct _ScalarPairs[f: _Evaluator](_PairSource):
    def pair(
        self, i: Int, k: Integer, denom: Integer, h: Rational, m: Rational, mut work: _Work,
    ) raises -> Tuple[Ball, Ball]:
        var x, y = _positions(k, denom, h, m, work.bits, work.context())
        var left = work._evaluate[Self.f](x)
        if not left.is_finite():
            return (left^, Ball.indeterminate())
        return (left^, work._evaluate[Self.f](y))


def _sum_pairs[P: _PairSource](
    source: P, pairs: List[Tuple[Integer, Integer]], denom: Integer, h: Rational, m: Rational,
    order: _Order, mut work: _Work,
) raises -> Optional[Ball]:
    var c = work.context()
    var total = Ball(0, precision=work.bits)
    for i in range(len(pairs)):
        var w = _cell(pairs[i][1], denom, work.bits)
        var left, right = source.pair(i, pairs[i][0], denom, h, m, work)
        if not left.is_finite() or not right.is_finite():
            return None
        total = fma(w, add(left, right, context=c), total, context=c)
    var scaled = multiply(h, total, context=c)
    if not scaled.is_finite():
        return None
    return add_error(scaled, order.remainder())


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


struct _Probes:
    """Space out repeated refusals until a successful rule or a fresh tree."""
    var skip: Int
    var spacing: Int
    var recent: Bool

    def __init__(out self):
        self.skip = 0
        self.spacing = 0
        self.recent = False

    def ready(mut self) -> Bool:
        if self.skip:
            self.skip -= 1
            return False
        return True

    def missed(mut self):
        self.skip = max(0, self.spacing - 1)
        self.spacing = max(1, min(self.spacing, Int.max // 2) * 2)

    def accepted(mut self, order: _Order):
        self.spacing = 0
        self.skip = 0
        self.recent = self.recent or not order.fits or order.log_rho == 3


trait _GaussPanel(_PanelRule):
    """Use the same fallback and accounting for scalar and experimental panels."""
    comptime Fallback: _PanelRule & Defaultable & Deinitable

    def _order(
        mut self, lo: Rational, hi: Rational, depth: Int, mut work: _Work,
    ) raises -> Optional[_Order]: ...

    def _evaluate(
        mut self, lo: Rational, hi: Rational, order: _Order, mut work: _Work, *, root: Bool = False,
    ) raises -> Optional[Ball]: ...

    def _probe(mut self) -> Bool: ...
    def _missed(mut self): ...
    def _accepted(mut self, order: _Order): ...

    def _retain(self) -> Bool:
        return True

    def _try_simpson(
        mut self, lo: Rational, hi: Rational, nodes: Int, indices: Tuple[Int, Int, Int],
        mut samples: _Samples, mut work: _Work, mut saved_image: Optional[Ball],
    ) raises -> Optional[Ball]:
        return None

    def area(
        mut self, lo: Rational, hi: Rational, depth: Int, indices: Tuple[Int, Int, Int],
        mut samples: _Samples, mut work: _Work,
    ) raises -> Ball:
        var real = Self.Fallback()
        if self._probe():
            var order = self._order(lo, hi, depth, work)
            if order and order.value().fits:
                var saved_image: Optional[Ball] = None
                if order.value().recovered:
                    var cheap = self._try_simpson(lo, hi, order.value().n, indices, samples, work, saved_image)
                    if cheap:
                        return cheap.value()
                var area = self._evaluate(lo, hi, order.value(), work, root=depth == 0)
                if area and area.value().is_finite():
                    self._accepted(order.value())
                    return area.value()
                if saved_image:
                    self._missed()
                    return _range_bound(lo, hi, saved_image.value(), work)
            self._missed()
            if self._retain() and order and not order.value().fits:
                # Secure the real cover first when even the highest order
                # misses its allowance. Keep only a tighter enclosure.
                var cover = real.area(lo, hi, depth, indices, samples, work)
                if _worth_refining[Self.Fallback.uses_points](cover, order.value(), depth, work):
                    var wider = self._evaluate(lo, hi, order.value(), work, root=False)
                    if wider and _tighter(wider.value(), cover):
                        self._accepted(order.value())
                        return wider.value()
                return cover^
        return real.area(lo, hi, depth, indices, samples, work)


struct _Gauss[f: _Evaluator, fourth: _Evaluator, certify: _AnalyticBound, smooth: Bool](_GaussPanel):
    comptime Fallback = _RealRule[Self.f, Self.fourth, Self.smooth]
    comptime uses_points = Self.Fallback.uses_points
    var goal: Int
    var cell_bits: Int
    var probes: _Probes
    var partition_width: Optional[Rational]

    def __init__(out self, goal: Int):
        self.goal = goal
        self.cell_bits = table.select_bits(min(goal, table.max_bits) + 8)
        self.probes = _Probes()
        self.partition_width = None

    def set_partition_width(mut self, width: Optional[Rational]):
        self.partition_width = width

    def initial_reserve(self) -> Int:
        # A Gauss panel can leave both endpoints of the next piece
        # unsampled. Allow a fourth derivative and three fresh points.
        return 4 if Self.smooth else 1

    def gap_reserve(self, depth: Int) -> Int:
        # Allow another path as deep as this one at two range calls
        # per split. Every level already has two entries in the tree.
        return 2 * depth

    def begin_precision(mut self):
        self.probes = _Probes()

    def _probe(mut self) -> Bool:
        return self.probes.ready()

    def _missed(mut self):
        self.probes.missed()

    def _accepted(mut self, order: _Order):
        self.probes.accepted(order)

    def _try_simpson(
        mut self, lo: Rational, hi: Rational, nodes: Int, indices: Tuple[Int, Int, Int],
        mut samples: _Samples, mut work: _Work, mut saved_image: Optional[Ball],
    ) raises -> Optional[Ball]:
        comptime if Self.smooth:
            # With the same callback in both slots (e.g. exp), the
            # derivative probe is itself the reserved range evaluation.
            # Compare specializations because thin functions lack __eq__.
            comptime shared = Self.Fallback == _RealRule[Self.f, Self.f, True]
            if self.goal <= nodes and work.available(nodes + (1 if shared else 2)):
                var d4 = work.interval[Self.fourth](lo, hi)
                if d4.is_finite():
                    # Count the derivative already paid for. Four calls
                    # buy the first panel or one split with shared points.
                    # Estimate fifth-order decay as in _worth_refining.
                    var panels = (work.max_calls - work.calls + 1) // 4
                    var scale = (hi - lo) ** 5 * d4.magnitude_upper().to_rational_exact()
                    if scale == 0 or _narrow_enough(scale / (2880 * Rational(panels) ** 5), self.goal):
                        var area = _simpson_bound[Self.f](lo, hi, indices, samples, work, d4)
                        if area and area.value().is_finite():
                            # Spend the projected splits on real refinement.
                            self.probes.skip = 2 * (panels - 1)
                            return area
                        if not work.available(nodes + 1):
                            comptime if shared:
                                return _range_bound(lo, hi, d4, work)
                            var ranges = _RealRule[Self.f, Self.fourth, False]()
                            return ranges.area(lo, hi, 0, indices, samples, work)
                comptime if shared:
                    if not work.available(nodes + 1):
                        # The last Gauss node can now use the entire budget.
                        saved_image = d4^
        return None

    def _order(
        mut self, lo: Rational, hi: Rational, depth: Int, mut work: _Work,
    ) raises -> Optional[_Order]:
        var local = self.goal + min(depth, Int.max - self.goal)
        # Give initial pieces the larger of their tree share (2^-depth)
        # and their width share. Scale the screening comparison only.
        # The certified remainder always uses the full panel half-width.
        var discount: Optional[Rational] = None
        if self.partition_width:
            var scaled = (hi - lo) * Rational(Integer(1) << depth)
            if scaled > self.partition_width.value():
                discount = self.partition_width.value() / scaled
        var original = _screen[Self.certify, 2, table.first, table.last, table.stride](
            lo, hi, local, work, try_smaller=depth == 0, discount=discount,
        )
        if original and original.value().log_rho == 2:
            var other = _expand[Self.certify, Self.smooth, table.first, table.last, table.stride](
                lo, hi, local, depth, original.value(), self.probes.recent, work, discount=discount,
            )
            if other:
                return other
        return original

    def _evaluate(
        mut self, lo: Rational, hi: Rational, order: _Order, mut work: _Work, *, root: Bool = False,
    ) raises -> Optional[Ball]:
        if not work.available(order.n):
            return None
        var required = max(2 * order.log_rho * order.n, work.bits)
        if required > self.cell_bits and self.cell_bits < table.max_bits and not (
            root and work.bits == self.goal + 16 and order.can_delay(self.goal, self.cell_bits)
        ):
            self.cell_bits = table.select_bits(required)
        return _sum_pairs(
            _ScalarPairs[Self.f](), table.pairs(order.n, self.cell_bits), Integer(1) << self.cell_bits,
            (hi - lo) / 2, (hi + lo) / 2, order, work,
        )
