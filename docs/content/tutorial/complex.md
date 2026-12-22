# Complex numbers

Pick `ExactComplex` when you need exact rational real and imaginary parts, or
`Complex` when you need arbitrary-precision floating-point parts and complex
elementary functions. For guaranteed bounds on uncertain complex numbers, see
[`ComplexBall`](balls.md#rectangles-in-the-complex-plane).

[`Complex`](../reference/complex.md) pairs two [`Float`](../reference/float.md)
components that can even have different precisions, and rounds each arithmetic
result once per component—so multiplying `(a + bi)(c + di)` computes `ac - bd`
and `ad + bc` without rounding the four intermediate products first.

## Values and components

Build a `Complex` from real components or from strings like `"3-4j"`. Use a
`ComplexContext` to configure real and imaginary precisions, rounding modes, and
traps separately, or pass an `ArithmeticContext` to share settings across both
parts (exponent bounds must match).

<!-- example: docs/examples/complex_values.mojo -->

`real()` and `imag()` return independent `Float` copies—mutating them won't
affect the original `Complex`.

## Arithmetic

Mix `Complex` with `Integer`, `Rational`, and `Float` in either operand order.
Real operands only touch the real part where appropriate, so adding real `+0.0`
keeps an imaginary `-0.0` intact.

<!-- example: docs/examples/complex_arithmetic.mojo -->

When the result fits in the format, `(3+4j) * (1-2j)` is exact `11-2j` and
`25 / (3+4j)` is exact `3-4j`. Compound updates like `z *= z` keep `z`'s
component formats; pass `context=` to a named function when you want different
output formats.

## Magnitudes and square roots

`abs(z)` returns the magnitude `|z|` and `norm_sqr(z)` returns `|z|^2`, both as
a `Float`. `sqrt(z)` returns the principal square root:

<!-- example: docs/examples/complex_functions.mojo -->

On the negative real axis, the sign of the imaginary zero chooses the side of
the branch cut: `sqrt(-4+0j)` is `2j`, while `sqrt(-4-0j)` is `-2j`.

## Powers and phase cycling

`z ** n` and `pow_int(z, n)` accept positive, zero, and negative integer
exponents of any width:

<!-- example: docs/examples/complex_powers.mojo -->

Powers of `i` cycle every four steps, so even enormous exponents stay cheap.

## Elementary functions

`exp`, `log`, trig, hyperbolic, their inverses, and `pow` all support `Complex`
inputs and round each output component once:

<!-- example: docs/examples/complex_elementary.mojo -->

`log` returns the principal value (`log(Complex(-2))` has real part `log(2)` and
imaginary part `pi`). See the
[branch-cut conventions](../reference/complex.md#elementary-functions) when
combining elementary functions with their inverses. Real `Float` functions stay
real—construct a `Complex` explicitly when you want a complex result.

## Keep complex fractions exact

`ExactComplex` stores two `Rational` parts so arithmetic and integer powers stay
completely exact (division by zero raises). `sqrt_exact` returns `Optional`,
succeeding only when both parts of the principal square root are rational:

<!-- example: docs/examples/exact_complex_values.mojo -->

Call `to_complex(context=...)` when you are ready to round or call elementary
functions. `ExactComplex` supports text, JSON, and `Dict` keys, and is currently
scalar-only (convert to `Complex` or `ComplexBall` before building a batch).

Next: [Calculations with bounds](balls.md) — or see the
[Complex reference](../reference/complex.md) and
[ExactComplex reference](../reference/exact_complex.md).
