"""Handle a conversion limit and an incompatible broadcast by inspecting fields."""

from apn_mojo import ConversionLimits, Integer, ShapeErrorKind, broadcast_shape


def main() raises:
    var limits = ConversionLimits(max_digits=2)
    for text in ["12", "123", "1x"]:
        def read(b: ConversionLimits) raises {text} -> Integer:
            return Integer.parse(String(text), limits=b)

        try:
            print("value", limits.convert[Integer](read))
        except failure:
            if case .some(limit) = failure.limit:
                print(limit.name, "needs", limit.requested, "allowed", limit.allowed)
            else:
                print("other conversion failure for", text)

    try:
        _ = broadcast_shape([2, 3], [4])
    except failure:
        if failure.kind != ShapeErrorKind.incompatible:
            raise failure
        print("incompatible axis", failure.axis.value(), "sizes", failure.actual, failure.expected)
