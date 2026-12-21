"""Keep a nonzero fill without materializing a trillion elements."""

from apn_mojo import Float, Integer, SparseBatch, add, exp, integer, sparse_map, sum


def main() raises:
    var x = SparseBatch[Float](
        shape=[1_000_000, 1_000_000], fill=Float(0),
        indices=[7, 42], values=[Float(1), Float(2)],
    )
    var y = exp(value=x)
    print("logical elements", y.size())
    print("stored entries", y.stored_count())
    print("implicit value", y[3, 9])

    var shifted = add(left=x, right=Float(1))
    print("shifted fill", shifted[0])
    print("zeros", x.is_zero().count())

    var column = x.transpose().at(0, 7)
    print("sparse column", column.size(), column.stored_count(), column[0])

    var rows = sum(x, axis=1)
    print("row totals", rows.size(), rows.stored_count(), rows[0])
    print("nonzero total", sum(x[~x.is_zero()]))

    var a = SparseBatch[Integer](shape=[2, 3], fill=-3, indices=[1, 4], values=[0, 3])
    var b = sparse_map[integer.abs](a)
    print("remaining indices", b.indices())
    print("dense result", b.to_dense(max_elements=6))

    var row = SparseBatch[Integer](shape=[3], fill=3, indices=[2], values=[-1])
    var total = add(a, row)
    print("aligned indices", total.indices())
    print("broadcast sum", total.to_dense(max_elements=6))
