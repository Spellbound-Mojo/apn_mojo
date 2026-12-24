"""Measure prebuilt Ball dots and their caller, with exact result endpoints."""

from std.benchmark import keep
from std.sys import argv
from std.time import perf_counter_ns
from apn_mojo import ArithmeticContext, Ball, FloatFormat, Integer, Rational, ball, ldexp
from apn_mojo.ball._dot import _ball_dot


def _value(i: Int, p: Int, mode: String, c: ArithmeticContext) raises -> Ball:
    var top = Integer(1) << (p - 1)
    var m = top + top // (2 + i % 19) + (i * 479 % 4093)
    var shift = i * 67 % 13 - 6 - p
    if mode == "decay" and i % 2 == 0:
        shift -= i // 2
    var x = ldexp(-m if i % 7 < 3 else m, shift, context=c)
    if mode == "exact":
        return Ball(x)
    return Ball(x, ldexp(1, shift - 2, context=c))


@no_inline
def _call[hyp: Bool](a: Ball, xs: List[Ball], ys: List[Ball], p: Int) raises -> Ball:
    comptime if hyp:
        return ball.hyp2f1(a, a, xs[0], ys[0])
    else:
        return _ball_dot(a, xs, ys, p)


def _time[hyp: Bool](a: Ball, xs: List[Ball], ys: List[Ball], p: Int, target: Int) raises:
    var witness = _call[hyp](a, xs, ys, p)
    var start = perf_counter_ns()
    keep(_call[hyp](a, xs, ys, p).accuracy_bits())
    var reps = max(1, min(50000, target // max(1, perf_counter_ns() - start)))
    var sink = 0
    start = perf_counter_ns()
    for _ in range(reps):
        sink += _call[hyp](a, xs, ys, p).accuracy_bits()
    var elapsed = perf_counter_ns() - start
    keep(sink)
    if not witness.is_finite() or sink != reps * witness.accuracy_bits():
        raise Error("Nonfinite or inconsistent Ball result.")
    print(elapsed, reps, witness.lower_rational(), witness.upper_rational())


def main() raises:
    var args = argv()
    var mode = args[1]
    var n = Int(args[2])
    var p = Int(args[3])
    var target = Int(args[4])
    if mode == "hyp":
        var a = Ball(1, precision=p)
        var b = Ball(2, precision=p)
        var x = Ball(Rational(5, 8), precision=p)
        _time[True](a, [b], [x], p, target)
        return
    var c = ArithmeticContext(format=FloatFormat(p))
    var xs = List[Ball](capacity=n)
    var ys = List[Ball](capacity=n)
    for i in range(n):
        xs.append(_value(2 * i, p, mode, c))
        ys.append(_value(2 * i + 1, p, mode, c))
    _time[False](Ball(Rational(-3, 8), precision=p), xs, ys, p, target)
