"""Structured diagnostics for conversions and batch shape checks."""


@fieldwise_init
struct ConversionLimitError(ImplicitlyCopyable, Writable):
    """The first inclusive conversion allowance that a call would exceed."""

    var name: StaticString
    """The corresponding keyword of `ConversionLimits`."""
    var requested: Int
    """Minimum cumulative amount needed at the failing check."""
    var allowed: Int
    """Configured allowance in the same units as `requested`."""
    var element: Optional[Int]
    """Zero-based logical batch element, when known."""

    def write_to(self, mut writer: Some[Writer]):
        """Write the limit diagnostic.

        Args:
            writer: The destination.
        """
        writer.write("Cannot convert numeric text/JSON")
        if case .some(index) = self.element:
            writer.write(" at logical element ", index, " (zero-based)")
        writer.write(
            ": ", self.name, " limit ", self.allowed,
            " would be exceeded (needs at least ", self.requested,
            "); use a smaller input/value or raise ", self.name,
            " in ConversionLimits. The destination is unchanged.",
        )


@fieldwise_init
struct ConversionError(ImplicitlyCopyable, Writable):
    """A failed call through `ConversionLimits.convert`.

    A present `limit` identifies a budget failure. Invalid text, invalid JSON
    and other conversion failures leave it empty. The original diagnostic
    includes any additional context supplied by the family or batch reader.
    """

    var cause: Error
    """Original error from the conversion."""
    var limit: Optional[ConversionLimitError]
    """Exceeded limit, if any."""
    var offset: Optional[Int]
    """Zero-based byte offset for shared JSON reader diagnostics."""
    var element: Optional[Int]
    """Zero-based logical batch element for reader or budget failures, when known."""

    def write_to(self, mut writer: Some[Writer]):
        """Write the original diagnostic.

        Args:
            writer: The destination.
        """
        writer.write(self.cause)


enum ShapeErrorKind:
    """Which constraint failed during shape validation."""

    case negative_dimension
    """A dimension is negative."""
    case overflow
    """The product of the dimensions exceeds the Int range."""
    case size_mismatch
    """The shape has the wrong number of elements."""
    case incompatible
    """Two trailing axes cannot broadcast."""


@fieldwise_init
struct ShapeError(ImplicitlyCopyable, Writable):
    """A rejected shape, with the offending dimension or element count."""

    var kind: ShapeErrorKind
    """The validation rule that failed."""
    var axis: Optional[Int]
    """Zero-based axis in the checked shape or broadcast result, absent for a size mismatch."""
    var actual: Int
    """Offending dimension, left broadcast dimension or computed element count."""
    var expected: Int
    """Lower bound for negative dimensions, upper bound for overflow, right broadcast dimension or required count."""
    var _message: StaticString

    def write_to(self, mut writer: Some[Writer]):
        """Write the layout diagnostic.

        Args:
            writer: The destination.
        """
        writer.write(self._message)
