# Exact fractions

Use [`Rational`](../reference/rational.md) when fractions need to stay exact
without any rounding drift. Scaling `3/4` of a cup from 6 servings to 10, for
instance, gives `5/4`—not a noisy floating-point approximation.

<!-- example: docs/examples/rationals.mojo -->

`Rational(numerator, denominator)` automatically reduces the fraction to lowest
terms with a positive denominator. Arithmetic always returns a `Rational`, even
when the result happens to be a whole number, and copies (as well as
`numerator()` and `denominator()`) stay independent when you update the
original.

- Need a native `Int`? `Int(value)` succeeds if the fraction is a whole number
  that fits in `Int`, and raises otherwise.
- Need to round to an `Integer`? Call `floor()` (toward $-\infty$), `ceil()`
  (toward $+\infty$), `trunc()` (toward `0`), or `round()` (nearest, ties to
  even).
- Dividing two `Integer`s with `/` gives a `Rational`. For negative powers, use
  `pow_rational` (integer `**` only accepts nonnegative exponents). Because Mojo
  variables keep fixed types, `my_int /= 2` won't turn an `Integer` into a
  `Rational`—start with a `Rational` variable or assign to a new one.

## Exact decimal input

Pass decimal numbers as strings so they never round through a hardware float
first: `Rational("0.1")` is exact `1/10`. The constructor also parses fractions
like `"3/4"` and scientific notation like `"1.5e-3"`.

<!-- example: docs/examples/rational_input.mojo -->

JSON stores the reduced numerator and positive denominator as decimal strings.
Pass `limits=ConversionLimits(...)` to cap input bytes, digits, or allocations
for a conversion call (later arithmetic isn't affected).

## Batches of fractions

[`Batch[Rational]`](../reference/batch.md) supports the same indexing, slicing,
and mask selections as every other batch type. Copies and slices stay unchanged
when you update the original.

<!-- example: docs/examples/rational_batches.mojo -->

## Exact batch calculations

Dividing integer batches produces a `Batch[Rational]`, and mixing integer counts
with rational rates keeps every step exact. Comparisons return a `Mask`, and
scalars or length-1 vectors broadcast across the batch.

<!-- example: docs/examples/rational_batch_math.mojo -->

In-place updates like `values += adjustment` only modify the destination batch.

## Exact totals and weights

`sum` gives an exact total, and `dot` computes an exact weighted sum across
integer or rational weights—returning a `Rational` whenever either batch is
rational. Divide by a nonzero total weight to get an exact weighted mean.

Give each portion equal weight with `mean_variance(portions, ddof=1)`.
The three portions below have mean `11/20` and sample variance `13/400`.
Weighting them by their counts changes the mean to `1/2`.

The final three calls use the readings `[1, 1, 7, 7]`. Each reading is
three units away from the mean of four, so the standard deviation is
three. Their squares sum to 100. Taking the square root gives the norm
of ten, while dividing by four before the square root gives the root
mean square of five. Pass a context to choose the precision for these
`Float` results.

<!-- example: docs/examples/rational_reductions.mojo -->

Vector dot products require equal lengths and sum pairwise products without
allocating an intermediate product batch. Empty sums return `0`, empty products
return `1`, and `min`/`max` require at least one element.

## Rounding and signed powers

`.floor()`, `.ceil()`, and `.trunc()` on a rational batch return a
`Batch[Integer]`. Map `rational.abs` with `vmap` to take elementwise magnitudes
while staying in `Rational`.

You can raise a batch to a scalar integer exponent or an integer batch of
exponents, and map `pow_rational` for exact reciprocal powers of integers:

<!-- example: docs/examples/rational_batch_powers.mojo -->

Zero to a negative power raises with the failing element's index; `0 ** 0` is
`1`. `values **= exponent` applies the same rules in place.

## Updating exact quantities

`+=`, `-=`, `*=`, `/=`, and integral `**=` update rational batches
transactionally: if any element fails, the entire batch keeps its original
values.

<!-- example: docs/examples/rational_batch_updates.mojo -->

Use masked updates like `values[mask] *= rate` to update only selected entries.

## Saving exact batches

JSON preserves exact fractions across languages—saving a slice writes only its
selected elements, using version 1 for 1-D vectors and version 2 (with a
`shape`) for higher ranks:

<!-- example: docs/examples/rational_batch_json.mojo -->

One `ConversionLimits` budget covers the whole call (including both numerator
and denominator digits), and reusing it starts a fresh budget each time. JSON
input must already be reduced; use the text constructor for unreduced inputs
like `"2/4"`.

Next: [Floats of any precision](floats.md) — or browse the
[Rational reference](../reference/rational.md).
