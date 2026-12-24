"""Time round-once public dot products. Emit exact dyadic witnesses after timing."""

from std.benchmark import keep
from std.sys import argv
from std.time import perf_counter_ns
from apn_mojo import ArithmeticContext, Batch, Complex, Float, FloatFormat, Integer, dot, ldexp, set_num_threads, vdot


comptime _T[op: Int] = Float if op == 0 else Complex


@no_inline
def _call[op: Int](a: Batch[_T[op]], b: Batch[_T[op]]) raises -> Int:
    comptime if op == 0:
        return Int(rebind[Float](dot(a, b)).is_zero())
    elif op == 1:
        return Int(rebind[Complex](dot(a, b)).is_zero())
    else:
        return Int(rebind[Complex](vdot(a, b)).is_zero())


def _time[op: Int](a: Batch[_T[op]], b: Batch[_T[op]], target: Int) raises:
    keep(_call[op](a, b))
    var start = perf_counter_ns()
    var zero = _call[op](a, b)
    var pilot = max(1, perf_counter_ns() - start)
    var reps = max(1, min(50000, target // pilot))
    var sink = 0
    start = perf_counter_ns()
    for _ in range(reps):
        sink += _call[op](a, b)
    var elapsed = perf_counter_ns() - start
    keep(sink)
    if sink != zero * reps:
        raise Error("Inconsistent zero status.")
    comptime if op == 0:
        print("dot", elapsed, reps, rebind[Float](dot(a, b)).to_rational_exact())
    else:
        var check = rebind[Complex](vdot(a, b) if op == 2 else dot(a, b))
        print("vdot" if op == 2 else "complex", elapsed, reps, check.real().to_rational_exact(), check.imag().to_rational_exact())


def _value(i: Int, p: Int, spread: Int, c: ArithmeticContext) raises -> Float:
    var top = Integer(1) << (p - 1)
    var m = top + top // (2 + i % 19) + (i * 479 % 4093)
    var shift = i * 67 % (2 * spread + 1) - spread - p
    return ldexp(-m if i % 7 < 3 else m, shift, context=c)


def main() raises:
    var args = argv()
    var n = Int(args[1])
    var bits = Int(args[2])
    var spread = Int(args[3])
    var target = Int(args[4])
    set_num_threads(1)
    var c = ArithmeticContext(format=FloatFormat(bits))
    var a = List[Float](capacity=n)
    var b = List[Float](capacity=n)
    var z = List[Complex](capacity=n)
    var w = List[Complex](capacity=n)
    for i in range(n):
        var x = _value(4 * i, bits, spread, c)
        var y = _value(4 * i + 1, bits, spread, c)
        a.append(x)
        b.append(y)
        z.append(Complex(x, _value(4 * i + 2, bits, spread, c)))
        w.append(Complex(y, _value(4 * i + 3, bits, spread, c)))
    var left = Batch[Float](a^)
    var right = Batch[Float](b^)
    var u = Batch[Complex](z^)
    var v = Batch[Complex](w^)
    if args[5] == "reverse":
        right = right[::-1]
        v = v[::-1]
    _time[0](left, right, target)
    _time[1](u, v, target)
    _time[2](u, v, target)
