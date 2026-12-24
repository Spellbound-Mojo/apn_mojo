"""Compare exact JSON values, component flags and errors between two builds."""

from apn_mojo import (
    ArithmeticContext, Batch, Complex, ComplexContext, Float, FloatFormat, Integer, Rational, RoundingMode,
    dot, vdot, ldexp, set_num_threads,
)
from apn_mojo.batch.value import _complex_operand, _float_operand
from apn_mojo.complex._reductions import _dot_complex
from apn_mojo.float._reductions import _dot_float


def probe(z: Batch[Complex], w: Batch[Complex], conj: Bool) raises:
    try:
        var v, s = _dot_complex(_complex_operand(z), _complex_operand(w), conjugate=conj)
        print(v.to_json(), s)
    except e:
        print("error", e)


def main() raises:
    set_num_threads(1)
    var ys = [
        Float.zero(), Float.zero(negative=True), Float(1), Float(-2),
        Float.infinity(), Float.infinity(negative=True), Float.nan(),
    ]
    var zs = List[Complex]()
    for a in ys:
        for b in ys:
            zs.append(Complex(a, b))
    for z in zs:
        var a = Batch[Complex]([z])
        for w in zs:
            var b = Batch[Complex]([w])
            probe(a, b, False)
            probe(a, b, True)

    for n in [1, 3, 15, 63, 64, 65, 127, 128, 129, 1024, 16385]:
        var xs = List[Float]()
        var ys2 = List[Float]()
        var cs = List[Complex]()
        var ds = List[Complex]()
        var rs = List[Rational]()
        for i in range(n):
            var widths = [1, 23, 51, 53, 59, 60, 61, 63, 64, 65, 120, 127, 128, 129, 255]
            var p = widths[i % len(widths)]
            var q = widths[(i * 7 + 2) % len(widths)]
            var x = ldexp((Integer(1) << p) - 1, i % 71 - p, context=ArithmeticContext(format=FloatFormat(p)))
            var y = ldexp((Integer(1) << q) - 1, -(i % 43) - q, context=ArithmeticContext(format=FloatFormat(q)))
            if i % 5 < 2:
                x = -x
            xs.append(x)
            ys2.append(y)
            cs.append(Complex(x, y))
            ds.append(Complex(y, -x))
            rs.append(Rational(i - 2, 1 + i % 9))
        var x = Batch[Float](xs^)
        var y = Batch[Float](ys2^)[::-1]
        var z = Batch[Complex](cs^)
        var w = Batch[Complex](ds^)[::-1]
        var r = Batch[Rational](rs^)
        probe(z, w, True)
        probe(z, w, False)
        print(
            dot(z, x).to_json(), vdot(x, w).to_json(), vdot(z, r).to_json(),
            dot(r, w).to_json(), dot(r, y).to_json(),
        )
        for mode in [
            RoundingMode.nearest_even, RoundingMode.toward_positive, RoundingMode.toward_negative,
            RoundingMode.toward_zero, RoundingMode.away_from_zero,
        ]:
            var target = ArithmeticContext(format=FloatFormat(41), rounding=mode)
            var outfmt = ComplexContext(real=target, imag=ArithmeticContext(format=FloatFormat(112), rounding=mode))
            for conj in [False, True]:
                var value, status = _dot_complex(_complex_operand(z), _complex_operand(w), outfmt, conjugate=conj)
                print(value.to_json(), status)
            var t = _dot_float(_float_operand(x), _float_operand(y), target)
            print(Float(_rounded=t).to_json(), t.status)

    var lo = ArithmeticContext(format=FloatFormat(24, emin=-100, emax=100))
    var hi = ArithmeticContext(format=FloatFormat(53, emin=-200, emax=200))
    var z1 = Complex(1, 2, context=lo)
    var z2 = Complex(1, 2, context=hi)
    probe(Batch[Complex]([z1, z1]), Batch[Complex]([z1, z2]), False)
    probe(Batch[Complex]([z1, z2]), Batch[Complex]([z1, z2]), True)
    probe(Batch[Complex](), Batch[Complex](), False)
