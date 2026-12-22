# apn_mojo.float

Arbitrary-precision binary floating-point arithmetic where you control the
significand precision, exponent range, rounding mode, and error traps. Every
operation rounds its exact mathematical result once.

Start with the [Float tutorial](../tutorial/floats.md), see
[Precision and accuracy](../guides/precision.md) for choosing bit widths and
certifying digits, or [Float batches](batch.md#float-batches) for arrays.

```text
from apn_mojo import Float, FloatFormat, ArithmeticContext, RoundingMode, pi, sqrt
from apn_mojo import float  # single-family functions for vmap / lift
```

## Quick lookup

| What you want to do | Use |
|---|---|
| **Numbers, formats & rounding modes** | [`Float`](#Float), [`FloatFormat`](#FloatFormat), [`ArithmeticContext`](#ArithmeticContext), [`RoundingMode`](#RoundingMode) |
| **Fused multiply-add, neighbors & decimal** | [`fma`](#fma), [`nextafter`](#nextafter), [`ulp_distance`](#ulp_distance), [`spacing`](#spacing), [`shortest_decimal`](#shortest_decimal), [`ShortestDecimal`](#ShortestDecimal) |
| **Constants** | [`pi`](#pi), [`euler_e`](#euler_e), [`ln2`](#ln2), [`log2_10`](#log2_10), [`euler_gamma`](#euler_gamma), [`catalan`](#catalan) |
| **Elementary functions** | [`exp`](#exp), [`expm1`](#expm1), [`log`](#log), [`log1p`](#log1p), [`sin`](#sin), [`cos`](#cos), [`sin_cos`](#sin_cos), [`atan2`](#atan2), [`pow`](#pow), [`rootn`](#rootn) ([full table](#api-elementary-functions)) |
| **Probability and information** | [`logaddexp`](#logaddexp), [`log_expit`](#log_expit), [`logit`](#logit), [`entr`](#entr), [`kl_div`](#kl_div) ([full table](#api-probability-and-information)) |
| **Special functions** | [`gamma`](#gamma), [`gammaln`](#gammaln), [`erf`](#erf), [`ndtr`](#ndtr), [`ndtri`](#ndtri), [`lambertw`](#lambertw), [`zeta`](#zeta), [`hyp2f1`](#hyp2f1) ([full table](#api-special-functions)) |

## Formats, rounding and traps

A finite nonzero `Float` has the form $(-1)^s \cdot m \cdot 2^{e - p}$ with a
$p$-bit significand and `emin <= e <= emax`. Formats have no subnormals: values
smaller than $2^{\text{emin} - 1}$ round to zero or the smallest normal value
(ties halfway to zero go to zero under nearest-even).

<!-- example: docs/examples/float_formats.mojo -->

- **Automatic format selection (without a context):** `Integer`, `Rational`, and
  integer literals contribute no precision bits. Native floats contribute their
  significand precision (11 bits for `Float16`, 8 for `BFloat16`, 24 for
  `Float32`, 53 for `Float64`) with no exponent bounds. `Float` operands
  contribute their stored precision and bounds (bounds must match unless a
  context overrides them).
- **Explicit contexts:** Pass `context=ArithmeticContext(...)` to named
  functions to pick the output format, rounding mode, and traps. Use
  `format=value.format()` to keep a value's format while changing other options.
  Compound assignments (`+=`, etc.) always keep the destination's format.
- **Decimal input:** Bare float literals are rejected on purpose so you don't
  accidentally round through `Float64`. Use `Float("0.1")` to round the exact
  decimal directly, or `Float(Float64(0.1))` if you genuinely want the native
  float's stored binary value.
- **Traps & status:** Operators use nearest-even rounding with no traps. Named
  functions accept traps for `inexact`, `underflow`, `overflow`,
  `divide_by_zero`, and `invalid`. There are no hidden global status flags, and
  a trap raises before modifying any destination. See
  [ordered reductions](apn_mojo.md#ordered-reductions) for trap order in folds.

`FloatFormat.binary32()` and `FloatFormat.binary64()` match the IEEE normal
precisions and exponent ranges (still without subnormals). Use qualified
[`RoundingMode`](#RoundingMode) cases in code (such as
`RoundingMode.toward_zero`); `away_from_zero` rounds every inexact magnitude
outward.

## Special values

- Quiet NaNs propagate. `0 / 0`, `inf / inf`, `0 * inf`, and `inf - inf` produce
  `NaN` and flag `invalid`.
- Finite nonzero divided by signed zero gives signed infinity and flags
  `divide_by_zero`.
- Multiplication and division XOR signs. Like-signed zeros add to that sign;
  opposite zeros and exact cancellation give `-0.0` only when rounding toward
  negative infinity.
- `sqrt(-0.0)` is `-0.0`; `sqrt` of a negative nonzero value gives `NaN`
  (`invalid`). Any value to the 0th power is `1`, including `NaN` and infinity.
- Conversions to integers reject `NaN` and infinities.

## Comparisons & native output

- **Exact comparisons:** `==`, `<`, `<=`, `>`, `>=` compare exact stored values
  across formats and exponent bounds. `-0.0 == +0.0` is true; `NaN` compares
  unequal to everything, including itself. Put the `Float` on the left when
  comparing with a typed native number.
- **Total order & caching:** Use `total_cmp` for a total ordering,
  `same_representation` / `representation_cmp` for bit-exact equality, and
  [`FloatKey`](conversion.md#FloatKey) when you need a `Dict` key (since `Float`
  is not hashable under numeric equality). See
  [representation identity](../architecture/float.md#representation-identity-and-hashing).
- **Converting out:** `to_native[dtype]()` rounds directly to `Float16`,
  `BFloat16`, `Float32`, or `Float64` (native subnormals included).
  `to_native_exact[dtype]()` raises if rounding would be needed.
  `to_rational_exact()` returns the stored finite binary fraction losslessly.
  `floor`, `ceil`, `trunc`, and `round` (ties to even) return `Integer`.

## Text and JSON

Printing and `to_string()` produce the shortest decimal that reads back as the
same value in that `Float`'s format (`0.1`, `3.0`, `0.00001`). Numbers from
`1e-6` up to `1e21` use positional notation; outside that range they switch to
scientific notation. Pass `notation="positional"`, `"scientific"`, or
`"hexadecimal"` (or `to_string(16)` for exact hex like `0x1p-1`), and
`digits=n` with an optional rounding mode.

Text omits precision and exponent bounds; JSON keeps both. Decimal strings use
`e` exponents; `0x` and `0b` strings use `p` power-of-two exponents. Pass
`ConversionLimits` when parsing or formatting untrusted input.

<!-- example: docs/examples/float_interchange.mojo -->

## Elementary functions

Every elementary function (`exp`, `expm1`, `exp2`, `log`, `log1p`, `log2`,
`log10`, `sin`, `cos`, `tan`, `sin_cos`, `asin`, `acos`, `atan`, `atan2`,
`sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`, `pow`, `rootn`) rounds
correctly in every rounding mode—matching MPFR. Exact `Integer` and `Rational`
arguments like `1/3` are evaluated exactly before the single rounding.

Special values follow C99 Annex F: NaN propagates silently, poles like `log(0)`
and `atanh(1)` return infinity (`divide_by_zero`), and out-of-domain inputs
return `NaN` (`invalid`).

If certifying a rounding needs more working bits than `context.max_precision`
(default `max(8 * p, p + 4096)`), the call raises an error naming the function,
argument, and budget. Huge trigonometric arguments are the most common case,
since range reduction needs roughly as many bits of $\pi$ as the argument's
exponent. See [Correct rounding](../architecture/certified.md).

## Constants

`pi`, `euler_e`, `ln2`, `log2_10`, `euler_gamma`, and `catalan` return
correctly rounded values (128-bit nearest-even by default). `pi` and `ln2` use
compiled tables up to 4096 bits; other constants and higher precisions compute
fresh on each call without runtime caching. For interval enclosures of
constants, see [apn_mojo.ball](ball.md#constants-and-canonical-balls).

## Log probabilities and entropy

All ten functions use natural logarithms and round the final result once.
For example, in binary64, `expit(100)` rounds to one. Taking its logarithm
would give zero. With the same context, `log_expit(100)` retains the small
negative result, about $-3.72 \times 10^{-44}$. See the
[batch example](batch.md#numpy-style-functions) for both tails.

| Function | Value and boundary behavior |
|---|---|
| `logaddexp(x, y)` | Log of the sum of two exponentials. A negative infinity leaves the other argument unchanged. A positive infinity gives positive infinity. |
| `softplus(x)` | `logaddexp(x, 0)`. At negative infinity the result is positive zero. At positive infinity it is positive infinity. |
| `expit(x)` | The logistic sigmoid. Either signed zero gives one half. The limits are zero and one. |
| `log_expit(x)` | Log of the sigmoid. The limits are negative infinity and negative zero. |
| `logit(p)` | Log odds. Either signed zero gives negative infinity and one gives positive infinity. Both endpoints signal divide-by-zero. Values outside the unit interval signal invalid. |
| `xlogy(x, y)`, `xlog1py(x, y)` | Multiply `x` by `log(y)` or `log1p(y)`. Either signed zero weight gives positive zero. Otherwise a zero logarithm argument signals divide-by-zero and a negative argument signals invalid. |
| `entr(x)` | `-x * log(x)`. Zero and one give positive zero. Negative inputs and positive infinity give negative infinity. |
| `rel_entr(x, y)` | `x * log(x / y)`. A zero weight with nonnegative `y` gives positive zero. |
| `kl_div(x, y)` | `rel_entr(x, y) - x + y`. A zero weight with nonnegative `y` gives `y`, with positive zero for two zeros. The calculation retains the small result when the weights nearly agree. |

NaN propagates before any zero-weight rule. Invalid operations return NaN
unless trapped. Multiplying an infinite weight by a zero logarithm is
invalid. For a finite nonzero weight, a zero logarithm has the usual
product sign, including the sign of a zero increment in `xlog1py`.

For both divergence functions, equal positive finite weights give positive
zero. A negative weight or a positive weight against zero gives positive
infinity without a trap. Two positive infinities signal invalid. A positive
infinite first weight against a finite reference gives positive infinity.
For a positive finite first weight against positive infinity, `rel_entr`
gives negative infinity and `kl_div` gives positive infinity.

## Special functions

Special functions follow `scipy.special` names, accept exact `Integer` and
`Rational` arguments, and round correctly in every mode. `sici`, `shichi`, and
`fresnel` return pairs.

Key domain and branch notes:

- **`gamma` / `gammaln` / `digamma`**: `gamma(n) = (n - 1)!`; poles at $0$ and
  negative integers (`gamma(+-0) = +-inf`, negative integers give `NaN`;
  `gammaln` is $+\infty$ at $0$ and negative integers).
- **`Ci` / `Chi` (in `sici`, `shichi`)**: defined for $x > 0$ (`NaN` for $x < 0$).
  Fresnel integrals use $S(x) = \int_0^x \sin(\pi t^2 / 2)\,dt$.
- **`lambertw(x, k=0)`**: principal branch on $x \ge -1/e$; `k=-1` gives the
  lower branch on $[-1/e, 0)$.
- **`ndtr` / `log_ndtr` / `erfinv` / `ndtri`**: `ndtr` is the standard normal
  CDF (exact `0.5` at `0`); use `log_ndtr` to avoid underflow in the tails.
  `erfinv` and `ndtri` invert `erf` and `ndtr` on $(-1, 1)$ and $(0, 1)$.
- **`beta` / `betaln` / `poch`**: exact before rounding where the value is
  rational, matching SciPy at poles.
- **`zeta` / `polygamma`**: `zeta(x, q)` is Hurwitz zeta ($x > 1$); `zeta(x, 1)`
  (and root `zeta(x)`) is Riemann zeta everywhere except $x = 1$.
  `polygamma(n, x)` takes an `Integer` order (`n = 0` is `digamma`).
- **`gammainc` / `gammaincc`**: regularized lower $P(a, x)$ and upper
  $Q(a, x) = 1 - P(a, x)$ incomplete gamma functions, computed without
  cancellation.
- **`hyp1f1` / `hyp2f1` / `betainc`**: Kummer's $M(a, b, x)$, Gauss's
  ${}_2F_1(a, b; c; x)$ (real $x \le 1$, or polynomial everywhere when $a$ or $b$
  is a non-positive integer; `NaN` for $x > 1$ otherwise), and regularized
  incomplete beta $I_x(a, b)$.

See [Correct rounding](../architecture/certified.md#special-functions) for the
underlying methods and error bounds.

<!-- api: float -->
