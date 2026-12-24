"""One isolated timing sample of a certified solve, with a checked witness.

The Python runner validates the exact rational endpoints outside the timer.
"""

from std.benchmark import keep
from std.sys import argv
from std.time import perf_counter_ns
from apn_mojo import Ball, BallContext, Integer, Rational, ball
from apn_mojo.calculus import (
    IntegralResult, IntegralStop, RootResult, RootStop, bracket_root, integrate,
)
from probe import _exponential, _fifth, _fourth_of_fifth, _squared_minus_two, _three_x_minus_one


comptime Callback = def(Ball, /, *, context: BallContext) raises thin -> Ball


def _twice(x: Ball, /, *, context: BallContext) raises -> Ball:
    return ball.multiply(2, x, context=context)


def _three(x: Ball, /, *, context: BallContext) raises -> Ball:
    return Ball(3, precision=context.precision())


def _exp_minus_two(x: Ball, /, *, context: BallContext) raises -> Ball:
    return ball.subtract(ball.exp(x, context=context), 2, context=context)


def _missing(x: Ball, /, *, context: BallContext) raises -> Ball:
    return Ball.indeterminate()


def _scattered[period: Int](x: Ball, /, *, context: BallContext) raises -> Ball:
    # Select a few dyadic panels independent of evaluation order.
    if x.midpoint_rational().numerator() % period != 0:
        return Ball.indeterminate()
    return _exponential(x, context=context)


def _decay(x: Ball, /, *, context: BallContext) raises -> Ball:
    var y = ball.exp(ball.multiply(-16, x, context=context), context=context)
    return ball.multiply(16, y, context=context)


def _decay_fourth(x: Ball, /, *, context: BallContext) raises -> Ball:
    return ball.multiply(65536, _decay(x, context=context), context=context)


enum Method:
    case bisect
    case fixed
    case newton
    case ranges
    case simpson
    case gauss
    case eager
    case adaptive
    case gauss_range
    case retain
    case retain_range
    case monitor
    case monitor_range
    case ellipse_range
    case finest_range
    case cost_range
    case tight_first_range
    case tight_cost_range
    case guarded_range
    case deferred_range


@fieldwise_init
struct Job(ImplicitlyCopyable):
    var method: Method
    var lo: Rational
    var hi: Rational
    var goal: Int
    var budget: Int


union Outcome(ImplicitlyCopyable):
    case root(RootResult)
    case integral(IntegralResult)
    case plateau(Tuple[Ball, Int, Int])

    def calls(self) -> Int:
        match self:
            case .root(r):
                return r.evaluations()
            case .integral(i):
                return i.evaluations()
            case .plateau(p):
                return p[1]

    def report(self, *, allow_gap: Bool = False) raises:
        match self:
            case .root(r):
                if r.stop() != RootStop.goal_met or not r.unique_on_input():
                    raise Error("The root benchmark requires a unique, certified bracket.")
                var lo, hi = r.bounds().value()
                print("met", self.calls(), r.precision(), lo, hi)
            case .plateau(p):
                print("plateau", p[1], p[2], p[0].lower_rational(), p[0].upper_rational())
            case .integral(i):
                if not i.enclosure():
                    if allow_gap and i.stop() == IntegralStop.evaluation_limit:
                        var lo, hi = i.unresolved_panel().value()
                        print("gap", i.evaluations(), i.precision(), lo, hi)
                        return
                    raise Error("No complete enclosure for the benchmark integral.")
                var bound = i.enclosure().value()
                var status = String("met")
                if i.stop() == IntegralStop.evaluation_limit:
                    status = "calls"
                elif i.stop() == IntegralStop.precision_limit:
                    status = "precision"
                print(status, self.calls(), i.precision(), bound.lower_rational(), bound.upper_rational())


@no_inline
def _solve[f: Callback, d: Callback, root: Bool](job: Job) raises -> Outcome:
    comptime if root:
        var bits = max(32, job.goal + 16)
        var context = BallContext(bits)
        if job.method == Method.fixed:
            context = BallContext(bits, max_precision=bits)
        var result = bracket_root[f, d](
            job.lo, job.hi, width_bits=job.goal, max_evaluations=job.budget, context=context,
            newton=job.method == Method.newton,
        )
        return .root(result^)
    else:
        if job.method == Method.ranges:
            return .integral(integrate[f](job.lo, job.hi, abs_bits=job.goal, max_evaluations=job.budget))
        return .integral(integrate[f, d](job.lo, job.hi, abs_bits=job.goal, max_evaluations=job.budget))


def _peak_kib() raises -> Int:
    # Read inside the fresh Linux worker so Python's address space and
    # formatting the exact witness cannot raise the measured high-water mark.
    with open("/proc/self/status", "r") as source:
        var status = source.read(8192)
        for line in status.split("\n"):
            if line.startswith("VmHWM:"):
                return Int(line.split()[1])
    raise Error("Expected VmHWM in Linux /proc/self/status.")


def _measure[f: Callback, d: Callback, root: Bool](job: Job, target_ns: Int) raises:
    _time_case[_solve[f, d, root]](job, target_ns)


def _time_case[solve: def(Job, /) raises thin -> Outcome](job: Job, target_ns: Int) raises:
    var warm = job
    warm.goal = 4
    _time_solve[Job, solve](warm, job, target_ns)


def _time_solve[T: Movable, solve: def(T, /) raises thin -> Outcome](
    warm: T, job: T, target_ns: Int,
) raises:
    keep(solve(warm).calls())
    var before = _peak_kib()
    var start = perf_counter_ns()
    var witness = solve(job)
    var pilot = max(1, perf_counter_ns() - start)
    var peak = _peak_kib()
    # Warmed timing is independent of the single-solve memory measurement.
    var number = max(1, min(100000, target_ns // pilot))
    var sink = 0
    start = perf_counter_ns()
    for _ in range(number):
        sink += solve(job).calls()
    var elapsed = perf_counter_ns() - start
    keep(sink)
    if sink != number * witness.calls():
        raise Error("Callback count varied between solves.")
    print(number, elapsed, before, peak)
    witness.report()


def main() raises:
    var args = argv()
    if len(args) != 6:
        raise Error("Pass workload, method, goal bits, call budget and sample nanoseconds.")
    var key = args[1]
    var mode = args[2]
    var job = Job(Method.bisect, 0, 1, Int(args[3]), Int(args[4]))
    var target = Int(args[5])
    if key == "exp" and mode == "fallback":
        job.method = .simpson
        _measure[_exponential, _missing, False](job, target)
        return
    if key == "exp" and (mode == "few" or mode == "rare"):
        job.method = .simpson
        if mode == "few":
            _measure[_exponential, _scattered[17], False](job, target)
        else:
            _measure[_exponential, _scattered[257], False](job, target)
        return
    if mode == "newton":
        job.method = .newton
    elif mode == "fixed":
        job.method = .fixed
    elif mode == "range":
        job.method = .ranges
    elif mode == "simpson":
        job.method = .simpson
    elif mode != "bisect":
        raise Error("Unknown method.")
    var root = mode != "range" and mode != "simpson"
    if key == "sqrt2" and root:
        job.lo = Rational(1)
        job.hi = Rational(2)
        _measure[_squared_minus_two, _twice, True](job, target)
    elif key == "log2" and root:
        _measure[_exp_minus_two, _exponential, True](job, target)
    elif key == "third" and root:
        job.hi = Rational(2, 3)
        _measure[_three_x_minus_one, _three, True](job, target)
    elif key == "exp" and not root:
        _measure[_exponential, _exponential, False](job, target)
    elif key == "decay" and not root:
        _measure[_decay, _decay_fourth, False](job, target)
    elif key == "fifth" and not root:
        _measure[_fifth, _fourth_of_fifth, False](job, target)
    else:
        raise Error("Unknown workload or incompatible method.")
