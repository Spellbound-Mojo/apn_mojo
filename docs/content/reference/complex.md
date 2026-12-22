# apn_mojo.complex

Complex floating-point arithmetic where real and imaginary `Float` parts can
have independent precisions and rounding modes, and each arithmetic result
rounds once per component.

Start with the [Complex tutorial](../tutorial/complex.md), see
[Complex batches](batch.md#complex-batches) for arrays, or
[Complex reductions](apn_mojo.md#complex-sum) for `sum`, `dot`, and `vdot`. For
exact Gaussian rationals, see [`apn_mojo.exact_complex`](exact_complex.md).

```text
from apn_mojo import Complex, ComplexContext, ArithmeticContext, FloatFormat
from apn_mojo import complex  # single-family functions for vmap / lift
```

## Quick lookup

| What you want to do | Use |
|---|---|
| **Create values & configure component precision** | [`Complex`](#Complex), [`ComplexContext`](#ComplexContext) |
| **Magnitude, argument & components** | [`abs`](#abs), [`norm_sqr`](#norm_sqr), [`angle`](#angle), [`conjugate`](#conjugate), [`real`](#real), [`imag`](#imag) |
| **Arithmetic & powers** | [`add`](#add), [`subtract`](#subtract), [`multiply`](#multiply), [`divide`](#divide), [`reciprocal`](#reciprocal), [`sqrt`](#sqrt), [`pow`](#pow), [`pow_int`](#pow_int) |
| **Complex elementary functions** | [`exp`](#exp), [`log`](#log), [`sin`](#sin), [`cos`](#cos), [`tan`](#tan), [`sinh`](#sinh), [`cosh`](#cosh), [`tanh`](#tanh) ([full table](#api-elementary-functions)) |

## Formats and contexts

- Without a context, `Float` components keep their formats, an exact component
  adopts its partner's format, and two exact components default to 128 bits.
  Typed native floats contribute their significand precision. Exponent bounds
  must match across components.
- Pass an `ArithmeticContext` to apply the same settings to both components, or
  a `ComplexContext` to control real and imaginary settings separately (with
  shared exponent bounds).
- Components accept integers, rationals, `Float` values, integer literals,
  native integers (up to 64 bits), and typed native floats. Decimal text or
  `Rational` keeps full accuracy until the final component rounding.

## Rules and special values

- Real operands affect only the part they mathematically touch: adding real
  `+0.0` to `(1, -0.0)` preserves the imaginary `-0.0`, while adding complex
  `(+0.0, +0.0)` can change it. Nonfinite arithmetic follows MPC rules (see
  [Complex architecture](../architecture/complex.md#special-values)).
- `abs` returns the magnitude and `norm_sqr` returns its square, both as a
  `Float` using the wider component precision unless you pass a context.
- `sqrt` returns the principal square root, respecting the imaginary zero's sign
  on a branch cut. `pow_int` accepts integer exponents of any sign and size.
- Equality compares exact stored values across formats (`-0.0 == +0.0`, `NaN`
  compares unequal to everything, and real comparison requires a zero imaginary
  part). Put the `Complex` on the left when comparing with a native value. Use
  [`ComplexKey`](conversion.md#ComplexKey) for representation-based `Dict` keys.

## Elementary functions

`exp`, `log`, `sqrt`, `pow`, `sin`, `cos`, `tan`, `sinh`, `cosh`, `tanh`,
`asin`, `acos`, `atan`, `asinh`, `acosh`, and `atanh` round each part correctly
in its own mode (matching MPC), and `angle` returns a correctly rounded `Float`.
Special values follow C99 Annex G.

On a branch cut, the sign of a zero part chooses the side: `log(-1 + 0i)` is
$\pi i$ and `log(-1 - 0i)` is $-\pi i$ (unsigned zero uses counter-clockwise
continuity). `pow(z, w)` evaluates $\exp(w \log z)$ and stays exact where
possible (`pow(-4, 1/4)` is `1 + i`). Like `Float` functions, calls raise if
certification exceeds `context.max_precision`.

## Text and JSON

Accepted input forms include `"3"`, `"4j"`, `"-j"`, `"3+4j"`, `"3-4i"`,
`"3+j"`, `"(3+4j)"`, `"(3,4)"`, and `"Complex(3, 4)"` (lowercase `i` or `j`
suffixes; each component follows `Float` text rules).

<!-- example: docs/examples/complex_interchange.mojo -->

`to_string()` writes shortest decimal components; `to_string(16)` writes exact
hexadecimal components without format metadata. JSON preserves both values and
formats. Under `ConversionLimits`, a `Complex` counts as one logical value
with a shared budget for both parts.

<!-- api: complex -->
