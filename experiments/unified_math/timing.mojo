"""Change just the ops import to compare the two forms of the same calls."""

from std.time import perf_counter_ns
from apn_mojo import Batch, Integer, Float, ArithmeticContext, FloatFormat, sin, add, set_num_threads
from apn_mojo import batch as ops


def main() raises:
    set_num_threads(1)
    var c = ArithmeticContext(format=FloatFormat.binary64())
    var zero = Float(0, context=c)
    var x = Float("0.3125", context=c)
    var z = Batch[Float]([zero])
    var one = Batch[Float](x)
    var data = List[Float]()
    for i in range(64):
        data.append(Float(i + 1, context=c))
    var xs = Batch[Float](data^)
    var tensor = xs.reshape([4, 4, 4]).transpose([1, 0, 2])
    var seq = Batch[Integer].from_iterable(range(4096))
    var row = Batch[Integer].from_iterable(range(32))
    var matrix = seq.reshape([128, 32])
    var checksum = 0
    comptime runs = (100000, 2000, 2500, 1250, 32, 32, 18, 80, 60, 180000)
    comptime for k in range(10):
        comptime n = runs[k]
        var start = perf_counter_ns()
        for i in range(n):
            comptime if k == 0:
                checksum += Int(sin(zero).is_zero())
            elif k == 1:
                checksum += Int(sin(x).is_finite())
            elif k == 2:
                checksum += Int(ops.sin(z)[0].is_zero())
            elif k == 3:
                checksum += Int(ops.sin(one).item().is_finite())
            elif k == 4:
                checksum += Int(ops.sin(xs)[i].is_finite())
            elif k == 5:
                checksum += Int(ops.sin(tensor)[0, i % 4, 1].is_finite())
            elif k == 6:
                var s, co = ops.sin_cos(xs)
                checksum += Int(s[i].is_finite()) + Int(co[i].is_finite())
            elif k == 7:
                checksum += Int(ops.add(seq, 7)[i])
            elif k == 8:
                checksum += Int(ops.add(matrix, row)[i, 1])
            else:
                checksum += Int(add(Integer(i), Integer(1)))
        print((perf_counter_ns() - start) // n)
    print(checksum)
