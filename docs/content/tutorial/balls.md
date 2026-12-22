# Calculations with guaranteed bounds

Use [`Ball`](../reference/ball.md) when you need to know *how much* uncertainty
your answer could have. A `Ball` stores a midpoint $m$ and a nonnegative radius
$r$, standing for every real number in $[m - r, m + r]$. Every operation carries
both input uncertainty and rounding error forward so the returned interval is
guaranteed to contain every mathematically possible answer.

## From a measurement to a result

Say you measure a length as `3` plus or minus `1/8`. `Ball(3, Rational(1, 8))`
represents that interval, and squaring it encloses every possible area.
`BallContext(64)` chooses 64 bits for the midpoint—it controls rounding noise,
not the physical accuracy of your measurement.

<!-- example: docs/examples/ball_values.mojo -->

- `midpoint()` and `radius()` return the stored `Float` components.
- `lower()` and `upper()` give outward-rounded `Float` endpoints;
  `lower_rational()` and `upper_rational()` give the exact rational endpoints.
- Exact inputs can still need a nonzero radius: `Ball(Rational(1, 3))` encloses
  $1/3$ and `Ball("0.1")` encloses exact $1/10$. Passing an already-rounded
  `Float` encloses its stored value—it can't undo earlier rounding.

## Decide what the bounds establish

Balls don't define `<` or `==` because two overlapping intervals don't have a
single yes/no order. Instead:

- Call `ball.compare(a, b)` for a 5-way [`BallOrder`](../reference/ball.md#BallOrder)
  (`less`, `equal`, `greater`, `overlap`, or `undefined`). In the example above,
  every possible area is strictly above `8`, so `compare` returns
  `BallOrder.greater`.
- Use `certainly_*` methods when a condition must hold across the entire
  interval, `contains` / `contains_ball` / `overlaps` for endpoint checks, and
  `ball.hull(a, b)` to cover both intervals (including any gap between them).
- If part of an input interval leaves a function's domain (like dividing by a
  ball containing `0`), the result is an **indeterminate** ball. Check
  `is_indeterminate()` or `is_finite()` before reading finite endpoints.

## Understand why bounds widen

Each operation treats its inputs as independent intervals, so for an uncertain
`x`, `x - x` won't collapse to exact zero—it can only bound the difference of
two independent values in `x`. Simplifying algebraically before evaluating
produces much tighter bounds.

Raising midpoint precision shrinks rounding error, not measurement uncertainty.
To tighten a calculation, recompute from the original exact inputs or
measurements at higher working precision—widening an already-wide result won't
shrink its radius.

## Extract a result when the rounding is certain

`ball.to_float_if_certain(b, context=ctx)` returns `Some(Float)` only when
*every* point in `b` rounds to the exact same `Float` under `ctx`. In the
example, a 128-bit enclosure of `sqrt(2)` is tight enough to prove every single
bit of its 53-bit rounded value.

If it returns `None` because of rounding error, retry the calculation from the
original inputs with more working bits and a retry cap. See
[Precision and accuracy](../guides/precision.md) for a complete retry loop that
also certifies printed decimal digits.

## Rectangles in the complex plane

[`ComplexBall`](../reference/complex_ball.md) pairs two real balls into a
rectangle in the complex plane. `complex_ball.abs` returns a real `Ball`
bounding the modulus, and `complex_ball.hull` bounds each axis independently.

<!-- example: docs/examples/complex_ball_values.mojo -->

`to_complex_if_certain` succeeds only when both real and imaginary parts have a
unique rounded `Float`. Functions use principal branches: if a rectangle crosses
a branch cut (such as `log` around a negative real number), the output spans
both sides ($[-\pi, \pi]$), and a rectangle containing a singularity becomes
indeterminate.

## Work with many intervals

`Batch[Ball]` and `Batch[ComplexBall]` support indexing, views, masks, `batch.*`
functions (`batch.add`, `batch.exp`, `cumsum`, `cumprod`, plus `min`/`max` for
real balls), and custom mapping with `vmap` and `lift`. Ball batches don't
define arithmetic operators or batch JSON.

Next: [Batches and selections](batches.md) — or see the
[Ball reference](../reference/ball.md) and
[ComplexBall reference](../reference/complex_ball.md).
