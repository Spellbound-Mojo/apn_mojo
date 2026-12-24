"""Time public reductions on prebuilt Integer batches. Print exact results for compare.py."""

from std.benchmark import keep
from std.sys import argv
from std.time import perf_counter_ns
from apn_mojo import Batch, Integer, dot, mean_variance, set_num_threads, sum


@no_inline
def _run[op: Int](a: Batch[Integer], b: Batch[Integer]) raises -> Int:
    comptime if op == 0:
        return Int(sum(a).__bool__())
    elif op == 1:
        return Int(dot(a, b).__bool__())
    else:
        var m, v = mean_variance(a)
        return Int(m.numerator().__bool__()) + Int(v.numerator().__bool__())


def _sample[op: Int](a: Batch[Integer], b: Batch[Integer], target: Int) raises:
    keep(_run[op](a, b))
    var start = perf_counter_ns()
    var witness = _run[op](a, b)
    var pilot = max(1, perf_counter_ns() - start)
    var reps = max(1, min(50000, target // pilot))
    var sink = 0
    start = perf_counter_ns()
    for _ in range(reps):
        sink += _run[op](a, b)
    var elapsed = perf_counter_ns() - start
    keep(sink)
    if sink != witness * reps:
        raise Error("Inconsistent reduction result.")
    comptime if op == 0:
        print("sum", elapsed, reps, sum(a))
    elif op == 1:
        print("dot", elapsed, reps, dot(a, b))
    else:
        var m, v = mean_variance(a)
        print("mean_variance", elapsed, reps, m.numerator(), m.denominator(), v.numerator(), v.denominator())


def main() raises:
    var args = argv()
    var n = Int(args[1])
    var kind = args[2]
    var target = Int(args[3])
    set_num_threads(1)
    var xs = List[Integer](capacity=n)
    var ys = List[Integer](capacity=n)
    for i in range(n):
        var x = (i * 1471 + 151) % 65521 - 32760
        var y = (i * 9227 + 43) % 65519 - 32759
        if kind == "bits52":
            x = x * (1 << 37) + 19
            y = y * (1 << 37) - 27
        elif kind == "near62":
            x += 1 << 62
            y += 1 << 62
        var a = Integer(x)
        var b = Integer(y)
        if (kind == "mixed" and i % 101 == 0) or kind == "wide":
            a = (a << 165) + 1
            b = (b << 165) - 3
        elif kind == "limits":
            a = Integer(Int64.min)
            b = Integer(Int64.max) if i % 4 < 3 else Integer(Int64.min)
        elif kind == "unsigned":
            a = Integer(UInt64.max - UInt64(i))
            b = Integer(0) if i % 2 else -a
        xs.append(a^)
        ys.append(b^)
    var a = Batch[Integer](xs^)
    var b = Batch[Integer](ys^)
    if kind == "reverse":
        a = a[::-1]
    comptime for op in range(3):
        _sample[op](a, b, target)
