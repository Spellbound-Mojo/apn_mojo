"""Check both ends of every normal binary64 exponent field against the scalar API."""

from std.memory import bitcast
from std.testing import assert_equal, assert_true
from apn_mojo import ArithmeticContext, Float, FloatFormat, float
from profile_pairs import _shared


def main() raises:
    var ctx = ArithmeticContext(format=FloatFormat.binary64())
    var checked = 0
    # APN binary64 has no subnormals. The smallest native subnormal
    # rounds to zero and the largest rounds to the smallest normal.
    var high = (UInt64(1) << 52) - 1
    assert_true(Float(bitcast[DType.float64](UInt64(1)), context=ctx).is_zero())
    assert_true(Float(bitcast[DType.float64](high), context=ctx).same_representation(
        Float("0x1p-1022", context=ctx)
    ))
    for exponent in range(1, 2047):
        for fraction in [UInt64(0), high]:
            for sign in range(2):
                var bits = (UInt64(sign) << 63) | (UInt64(exponent) << 52) | fraction
                var x = Float(bitcast[DType.float64](bits), context=ctx)
                assert_true(x.is_finite() and not x.is_zero())
                var s, c = _shared(x)
                assert_true(s.same_representation(float.sin(x)))
                assert_true(c.same_representation(float.cos(x)))
                checked += 1
    assert_equal(checked, 8184)
    print("Matched both scalar outputs on", checked, "finite nonzero binary64 inputs")
