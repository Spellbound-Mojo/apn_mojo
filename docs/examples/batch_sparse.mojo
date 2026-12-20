"""Keep a nonzero fill without materializing a trillion elements."""

from apn_mojo import Float, Integer, SparseBatch, float, integer, sparse_map


def main() raises:
    var x = SparseBatch[Float](
        shape=[1_000_000, 1_000_000], fill=Float(0),
        indices=[7, 42], values=[Float(1), Float(2)],
    )
    var y = sparse_map[float.exp](x)
    print("logical elements", y.size())
    print("stored entries", y.stored_count())
    print("implicit value", y[3, 9])

    var a = SparseBatch[Integer](shape=[2, 3], fill=-3, indices=[1, 4], values=[0, 3])
    var b = sparse_map[integer.abs](a)
    print("remaining indices", b.indices())
    print("dense result", b.to_dense(max_elements=6))
