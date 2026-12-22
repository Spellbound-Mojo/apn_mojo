# Floats of any precision

With [`Float`](../reference/float.md), you pick how many bits of significand
precision your calculation needs. Every operation computes the exact
mathematical result and rounds it once to the target format. (Individual
operations round once, though a multi-step formula can still accumulate rounding
error across steps.)

## Choose a format

Use `FloatFormat` to set the significand bits and exponent bounds, and wrap it
in an `ArithmeticContext` when you also want a specific rounding mode or error
traps (like trapping division by zero). Each `Float` carries its own format;
rounding modes and traps apply per call.

<!-- example: docs/examples/float_values.mojo -->

Printing writes the shortest decimal that reads back to the exact same `Float`
in its format. In the 3-bit example above, `0.3` is the shortest decimal that
rounds back to $5 \cdot 2^{-4}$, and `to_string(16)` prints that exact binary
value as `0x5p-4`. Widening a `Float`'s precision later preserves its stored
value—it can't recover digits that were already rounded away.

Comparisons with integers and rationals compare exact stored values. `-0.0` and
`+0.0` compare equal, and `NaN` compares unequal to everything, including
itself.

## Arithmetic rounds once

Operators (`+`, `-`, `*`, `/`) infer the output format from their operands and
use nearest-even rounding with no traps. Named functions (`add`, `subtract`,
`multiply`, `divide`) take `context=` when you want to override the format,
rounding mode, or traps. Compound updates (`+=`, etc.) keep the destination's
format.

<!-- example: docs/examples/float_arithmetic.mojo -->

Exact `Integer` and `Rational` operands stay exact until the final rounding,
while typed native floats bring whatever binary approximation they already hold.
Dividing a finite nonzero value by zero returns a signed infinity unless you set
`trap_divide_by_zero=True`; `0 / 0` returns `NaN` unless `trap_invalid=True`.

Calling root `add` on an `Integer` and `Rational` returns an exact `Rational` by
default, or a rounded `Float` if you pass an `ArithmeticContext`.

## Functions

`sqrt`, `square`, `pow_int`, `ldexp`, and `fma` follow the same single-rounding
rule. `fma(a, b, c)` computes `a * b + c` without rounding the product first,
preserving small residuals that separate multiply and add would wipe out.

<!-- example: docs/examples/float_functions.mojo -->

`floor`, `ceil`, `trunc`, and `round` return an `Integer`, and
`to_integer_exact()` raises if a finite float isn't a whole number. For native
output, `to_native[dtype]()` rounds directly to `Float16`/`BFloat16`/`Float32`/`Float64`
(subnormals included), while `to_native_exact[dtype]()` raises if rounding would
be needed.

Use `sum` and `dot` for batch totals that round only once, or [`Ball`](balls.md)
when you need guaranteed error bounds. See
[Precision and accuracy](../guides/precision.md) to pick bit widths and certify
printed digits.

## Constants and elementary functions

Constants (`pi`, `euler_e`, `ln2`, `log2_10`, `euler_gamma`, `catalan`) and all
elementary functions (exponentials, logarithms, trig, hyperbolic, and inverses;
radians for trig) round once to the requested context. Exact `Integer` and
`Rational` inputs stay exact until that single rounding.

<!-- example: docs/examples/float_elementary.mojo -->

Call `sin_cos` when you need both values, and use `log1p(x)` or `expm1(x)` for
small `x` to avoid cancellation in `1 + x` or `exp(x) - 1`.

## Special functions

APN Mojo includes gamma and beta functions, error functions, normal CDF and
quantiles, zeta, Lambert W, incomplete gamma/beta, and hypergeometric functions,
using `scipy.special` names. See the
[Float reference](../reference/float.md#special-functions) for domains, branches,
and normalizations.

<!-- example: docs/examples/special_functions.mojo -->

In this example, `ndtr` is the standard normal CDF and `ndtri` is its quantile.
`gammaincc(a, x)` computes the upper tail directly without subtracting
`gammainc(a, x)` from `1`, and `log_ndtr` keeps relative accuracy deep in the
tails. Every real special function also has a
[Ball version](../reference/ball.md#special-functions) for interval bounds.

## Text input and formatting

How you construct a `Float` matters: `Float("19.95")` parses the decimal text
and rounds once directly to your format, whereas `Float(Float64(19.95))` imports
the 53-bit binary approximation already stored in `Float64`.

Printing and `to_string()` use positional notation (`0.00001`, `3.0`) from
`1e-6` up to `1e21` and scientific notation outside that range. Pass
`notation="positional"` or `"scientific"` to force one, `digits=n` for `n`
significant digits, or `notation="hexadecimal"` (`to_string(16)`) for exact
lossless hex. Use JSON whenever you also need to save precision and exponent
bounds.

<!-- example: docs/examples/float_text.mojo -->

Next: [Complex numbers](complex.md) — or see the
[Float reference](../reference/float.md) for neighbor spacing, shortest
decimals, and representation keys.
