"""Export a transposed matrix to Numax without flattening its shape."""

from apn_mojo import Batch, Integer
from apn_numax import to_numax


def main() raises:
    var x = Batch[Integer]([1, 2, 3, 4, 5, 6]).reshape([2, 3])
    var a = to_numax[DType.float64, 2](x.transpose())
    print(a.dim[0](), a.dim[1]())
    print(a.to_host())
