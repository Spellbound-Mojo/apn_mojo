"""Operation-local component statuses; no ordering of a complex result."""

from ..float.status import NumericStatus


struct ComplexStatus(Equatable, ImplicitlyCopyable, Writable):
    """Keep separate rounding information for the real and imaginary parts."""

    var _real: NumericStatus
    var _imag: NumericStatus

    def __init__(out self):
        """Start with all flags clear."""
        self._real = NumericStatus()
        self._imag = NumericStatus()

    @staticmethod
    def _make(real: NumericStatus, imag: NumericStatus) -> Self:
        var result = Self()
        result._real = real
        result._imag = imag
        return result

    def real(self) -> NumericStatus:
        """Return the status of the real part."""
        return self._real

    def imag(self) -> NumericStatus:
        """Return the status of the imaginary part."""
        return self._imag

    def inexact(self) -> Bool:
        """Return whether either component lost precision."""
        return self._real.inexact() or self._imag.inexact()

    def underflow(self) -> Bool:
        """Return whether either component signaled underflow."""
        return self._real.underflow() or self._imag.underflow()

    def overflow(self) -> Bool:
        """Return whether either component signaled overflow."""
        return self._real.overflow() or self._imag.overflow()

    def divide_by_zero(self) -> Bool:
        """Return whether either component signaled division by zero."""
        return self._real.divide_by_zero() or self._imag.divide_by_zero()

    def invalid(self) -> Bool:
        """Return whether either component signaled an invalid operation."""
        return self._real.invalid() or self._imag.invalid()

    def clear(mut self):
        """Reset both component statuses."""
        self = Self()

    def __eq__(self, rhs: Self) -> Bool:
        return self._real == rhs._real and self._imag == rhs._imag

    def write_to(self, mut writer: Some[Writer]):
        """Write the status of each component."""
        writer.write(
            "ComplexStatus(real=", self._real, ", imag=", self._imag, ")"
        )
