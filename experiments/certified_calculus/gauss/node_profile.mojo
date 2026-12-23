"""Compare scalar and vmap evaluation of the same certified Gauss nodes."""

from std.benchmark import keep
from std.sys import argv
from std.time import perf_counter_ns
from apn_mojo import Ball, BallContext, Batch, Integer, Rational, ball, set_num_threads, vmap
from measure import Callback
from probe import _exponential, _fifth
from rule import _cell
import _gauss_table as table


def _nodes(n: Int, bits: Int) raises -> List[Ball]:
    var points = List[Ball](capacity=n)
    var width = table.select_bits(bits)
    var denom = Integer(1) << width
    var half = Rational(1, 2)
    var c = BallContext(bits)
    for pair in table.pairs(n, width):
        var t = _cell(pair[0], denom, bits)
        points.append(ball.fma(half, -t, half, context=c))
        points.append(ball.fma(half, t, half, context=c))
    return points^


@no_inline
def _stream[f: Callback](xs: List[Ball], c: BallContext) raises -> List[Ball]:
    var ys = List[Ball](capacity=len(xs))
    for x in xs:
        ys.append(f(x, context=c))
    return ys^


def _evaluate[f: Callback](x: Ball, /, *, context: Optional[BallContext]) raises -> Ball:
    # vmap forwards an optional context. The integration callback
    # requires the explicit working precision supplied by _mapped.
    return f(x, context=context.value())


@no_inline
def _mapped[f: Callback](xs: List[Ball], c: BallContext) raises -> Batch[Ball]:
    return vmap[_evaluate[f]]()(Batch[Ball](xs), context=c)


def _erf(x: Ball, /, *, context: BallContext) raises -> Ball:
    return ball.erf(x, context=context)


def _sample[f: Callback](xs: List[Ball], c: BallContext, threads: Int, trial: Int) raises:
    set_num_threads(threads)
    var start = perf_counter_ns()
    var scalar = _stream[f](xs, c)
    var pilot = max(1, perf_counter_ns() - start)
    var mapped = _mapped[f](xs, c)
    for i in range(len(xs)):
        if not scalar[i].is_finite() or not scalar[i].same_representation(mapped[i]):
            raise Error("Mapped and scalar enclosures differ.")
    # Alternate the first method. Each process measures both using
    # exactly the same input balls, affinity and repetition count.
    var repeats = max(1, min(10000, 30_000_000 // pilot))
    var direct_ns = 0
    var mapped_ns = 0
    for i in range(2):
        start = perf_counter_ns()
        if (i + trial) % 2 == 1:
            for _ in range(repeats):
                var y = _mapped[f](xs, c)
                keep(y[0].is_finite())
            mapped_ns = perf_counter_ns() - start
        else:
            for _ in range(repeats):
                var y = _stream[f](xs, c)
                keep(y[0].is_finite())
            direct_ns = perf_counter_ns() - start
    print(repeats, direct_ns, mapped_ns)


def main() raises:
    var args = argv()
    if len(args) != 6:
        raise Error("Pass function, order, bits, threads and round.")
    var n = Int(args[2])
    var bits = Int(args[3])
    var threads = Int(args[4])
    var trial = Int(args[5])
    var xs = _nodes(n, bits)
    var c = BallContext(bits)
    if args[1] == "exp":
        _sample[_exponential](xs, c, threads, trial)
    elif args[1] == "erf":
        _sample[_erf](xs, c, threads, trial)
    elif args[1] == "fifth":
        _sample[_fifth](xs, c, threads, trial)
    else:
        raise Error("Unknown integrand.")
