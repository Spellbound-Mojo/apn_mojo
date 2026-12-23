"""Add log weights without exponentiating the original scores."""

from apn_mojo import ArithmeticContext, Batch, Float, FloatFormat, SparseBatch, logsumexp


def main() raises:
    var c = ArithmeticContext(format=FloatFormat.binary64(), trap_overflow=True)
    var scores = Batch[Float](
        [Float(1000), Float(999), Float(-1000), Float(-1000)], shape=[2, 2]
    )
    print(logsumexp(scores, axis=1, keepdims=True, context=c))

    # Each implicit zero represents a weight of one.
    var uniform = SparseBatch[Float](shape=[1_000_000_000_000], fill=Float(0))
    print(logsumexp(uniform, context=c))
