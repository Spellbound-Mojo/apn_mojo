# Choosing precision and checking accuracy

Pick enough working precision for your problem, then check that your final
digits are actually trustworthy. Single rounding protects each individual
operation, but input approximations and catastrophic cancellation can still
wipe out accuracy across a multi-step formula.

## Bits, digits, and working budgets

`FloatFormat` sets binary significand bits. Roughly $\lceil d \log_2(10) \rceil$
bits hold $d$ decimal digits—so 50 decimal digits need about 167 bits. Using
192 bits gives breathing room, though extra bits alone never prove all 50
printed digits are right.

| Setting | What it controls |
|---|---|
| `FloatFormat(192)` | Precision of stored `Float` values and rounded outputs |
| `ArithmeticContext(max_precision=8192)` | Internal working-precision cap used to certify a single rounding |
| `BallContext(256)` | Midpoint precision for interval arithmetic (the radius still bounds all error) |
| `to_string(digits=50)` | Displayed significant decimal digits (leaves the stored `Float` unchanged) |

Notice the difference: raising `max_precision` lets a function work harder to
certify the *same* output format (default cap: `max(8 * p, p + 4096)` bits),
while raising `FloatFormat` asks for more output bits.

Keep exact inputs exact as long as possible: start from `Rational("0.1")` or
`Float("0.1", context=ctx)` rather than `Float(Float64(0.1))`. If you retry at
higher precision, rebuild inputs from the original strings or exact values.

## Avoid losing a small result

Subtracting nearly equal large numbers exposes earlier rounding error. In the
example below, ordinary left-to-right addition loses `1` before the large terms
cancel, while `sum` keeps the exact total and rounds once—giving `1`:

<!-- example: docs/examples/precision.mojo -->

Reach for the same single-rounding tools whenever cancellation threatens: `dot`
for sums of products, `fma` for `a * b + c`, `log1p(x)` for `log(1 + x)`, and
`expm1(x)` for `exp(x) - 1` near zero.

## Certify the requested result

The second half of the example computes `sqrt(2)` as a `Ball` at increasing
precision until two independent checks pass:

1. `to_float_if_certain` confirms every point in the ball rounds to one unique
   192-bit `Float`.
2. Both outward endpoints format identically at 50 significant decimal digits,
   proving every printed digit is exact.

Always cap retries (1,536 bits here) and recompute every dependent step inside
the loop. Running a plain `Float` formula at two precisions and seeing them
agree is a handy sanity check, not a mathematical proof.

## When more precision does not help

A ball can stay wide because of input uncertainty, correlated repeated variables
(like `x - x`), or steep slopes near a singularity. Near zero, inspect the
absolute radius and endpoints rather than counting relative digits.

If a `Float` elementary or special function hits `max_precision`, it raises an
error naming the function, argument, and budget (huge trig arguments are the
classic culprit because range reduction needs extra bits of $\pi$). `Ball`
functions instead widen safely (e.g. `[-1, 1]` for `sin`/`cos`) or return an
indeterminate ball. See [Calculations with bounds](../tutorial/balls.md) and
[Elementary functions](../reference/float.md#elementary-functions).
