# apn_mojo

Start here for everyday imports. `apn_mojo` exports the main number types,
contexts, batch types, unified math functions, reductions, `lift`, `axpy`, and
thread controls.

Unified math functions work the same way on scalars, dense batches, and sparse
batches: `sin(value=x)` returns a scalar for a scalar, a `Batch` for a dense
batch, and a `SparseBatch` for a sparse batch (a rank-zero batch stays a batch).
When passing a function to `vmap` or `lift`, import its single-family version
from a subpackage like `apn_mojo.float` instead.

## Quick lookup

| What you want to do | Use |
|---|---|
| **Arithmetic & math on scalars or batches** | [`add`](#add), [`subtract`](#subtract), [`multiply`](#multiply), [`divide`](#divide), [`sqrt`](#sqrt), [`exp`](#exp), [`sin`](#sin), [`gamma`](#gamma) |
| **Probability and information** | [`logsumexp`](#working-with-log-weights), [`logaddexp`](#logaddexp), [`log_expit`](#log_expit), [`logit`](#logit), [`entr`](#entr), [`kl_div`](#kl_div) ([full table](#api-probability-and-information)) |
| **Mean and variance** | [`mean`, `variance`, `mean_variance`](#mean-and-variance) |
| **Standard deviation and magnitudes** | [`stddev`, `rms`, `norm`](#standard-deviation-rms-and-norm) |
| **Exact / single-rounded totals & dot products** | `sum`, `prod`, `dot`, `vdot`, `min`, `max`, `argmin`, `argmax` ([Reductions](#reductions)) |
| **Step-by-step rounded sums & dots** | [`sum_sequential`](#sum_sequential), [`sum_tree`](#sum_tree), [`dot_sequential`](#dot_sequential) |
| **Build custom reductions, scans & outer products** | [`lift`](#lift) ([Lifting binary functions](#lifting-binary-functions)) |
| **Scaled integer vector addition (`a * x + y`)** | [`axpy`](#axpy) |
| **Control worker threads** | [`set_num_threads`](#set_num_threads), [`get_num_threads`](#get_num_threads) |
| **Reproducible 64-bit hashes** | [`stable_hash`](#stable_hash) |
| **Import types & family tools** | [Re-exported from family packages](#api-reexports) |

## Elementwise naming conventions

- **`maximum(x, y)` / `minimum(x, y)`**: first operand wins on ties (so
  `maximum(-0, +0)` is `-0`, matching NumPy), and Float NaNs propagate.
  `clip(x, a_min, a_max)` clamps with a single rounding.
- **`floor`, `ceil`, `trunc`, `round`**: return `Integer` (`round` uses
  ties-to-even).
- **`reciprocal`**: computes `1 / x` in every family (exact for `Integer`,
  `Rational`, and `ExactComplex`).
- **Complex helpers**: `abs` (magnitude), `angle`, `conjugate`, `real`, `imag`.
- **Special functions**: follow `scipy.special` naming (`gammaln`, `expi`,
  `sici`, `shichi`, `fresnel`, `lambertw`, `ndtr`, `log_ndtr`, `erfinv`,
  `ndtri`, `beta`, `betaln`, `poch`, `zeta`, `polygamma`, `gammainc`,
  `gammaincc`, `betainc`, `hyp1f1`, `hyp2f1`, plus integer `comb` and
  `factorial2`).

See the [batch math table](batch.md#numpy-style-functions) and
[sparse batches](../tutorial/batches.md#sparse-batches-with-a-fill-value) for
broadcasting and fill-value rules.

<!-- api: apn_mojo -->

## Working with log weights

Use `logaddexp(x, y)` to add two weights already stored as logarithms.
For a batch of log weights, [`logsumexp(xs)`](batch.md#logsumexp) gives
the natural logarithm of their total weight. Use `axis=1` to compute
one total per row and `keepdims=True` to keep the column dimension.

In the first row below, `exp(1000)` would overflow binary64. In the second,
`exp(-1000)` would round to zero. Shifting by the largest score lets
`logsumexp` round both answers once in the requested format.

<!-- example: docs/examples/logsumexp.mojo -->

`Integer` and `Rational` inputs require an explicit `ArithmeticContext`.
`Float` inputs use the merged lane format by default. The result is a
`Float` per lane. Negative infinity contributes zero weight. An empty
lane or a lane of negative infinities gives negative infinity. A NaN
propagates even alongside positive infinity. Otherwise, positive infinity
wins. If the precision budget runs out before rounding is certain, APN
raises an error. See the [rounding algorithm](../architecture/reductions.md#summing-log-weights).

Use `expit(x)` for a probability from log odds and `log_expit(x)` for its
logarithm. `logit(p)` goes from a probability back to log odds. The
[Float reference](float.md#log-probabilities-and-entropy) lists boundary
values and traps. The [Ball reference](ball.md#probability-bounds)
describes valid intervals.

`entr`, `rel_entr` and `kl_div` return one contribution per element. Use
`sum` along the desired axis for a total. Each contribution is rounded
before the reduction when you use `Float`. For an enclosure of the entire
calculation, use `Ball` inputs.

## Lifting binary functions

For a hands-on walkthrough, see
[Vectorization with vmap and lift](../tutorial/vectorization.md).

`lift[f]()` turns any pure binary function into four array tools: `reduce`,
`accumulate`, `outer`, and a broadcasting call. It works on `Integer`,
`Rational`, `Float`, `Complex`, `Ball`, and `ComplexBall` values, plus `Bool`
functions on masks.

<!-- example: docs/examples/lift.mojo -->

A family function keeps its normal scalar input rules: `lift[ball.add]()`
accepts `Ball`, `Float`, `Integer`, and `Rational` inputs, while
`lift[float.add]()` accepts `Float`, `Integer`, and `Rational` inputs. Exact
inputs stay exact until the callback uses them. Wrap native variables and
decimal literals in the library type you want; integer literals keep their full
width automatically.

<!-- example: docs/examples/lift_inputs.mojo -->

| Call on `var op = lift[f](...)` | What it does |
|---|---|
| `op.reduce(xs, axis=0, keepdims=False, initial=None, context=None)` | Fold along selected axes (negative axes count from the end). `keepdims=True` keeps reduced axes as length 1. |
| `op.reduce(xs, axis=None, initial=None, context=None)` | Fold every element into a single scalar. |
| `op.accumulate(xs, axis=0, context=None)` | Compute running prefixes along an axis, keeping the input shape. |
| `op.outer(a, b, context=None)` | Evaluate all pairs, returning shape `a.shape() + b.shape()`. |
| `op(a, b, context=None)` | Call elementwise across broadcast-compatible shapes. |

Key options on `lift[f](...)`:

- **`identity=`** provides the result for an empty reduction. Without it (or a
  per-call `initial=`), reducing an empty selection raises.
- **`associative=True`** promises `f(f(a, b), c) == f(a, f(b, c))`, letting long
  reductions split across threads and combine chunks in order. Commutativity is
  not required. Leave `associative=False` (the default) for order-sensitive
  operations or when mixed inputs need `initial` to kick off the fold.
- **`exact=True`** (default) keeps intermediate `Float` and `Complex` fold
  values exact and rounds each returned total or prefix once. Intermediates must
  be representable as finite binary fractions (addition and multiplication work;
  `1/3` or `sqrt(2)` raises). Pass `exact=False` to round at every step—and
  leave `associative=False` when rounding changes grouping.

Other details:

- **Contexts:** For exact `Float`/`Complex` folds, `context=` sets the final
  rounding (otherwise formats merge from the inputs; all-exact inputs need an
  explicit context). For `exact=False`, `outer`, and direct calls, `context=` is
  forwarded to every callback. `Ball` and `ComplexBall` folds always forward
  `BallContext` step by step.
- **Masks:** Returning `Bool` produces a `Mask` from `outer` or a direct call.
  A `(Bool, Bool) -> Bool` function folds masks directly (without a numerical
  context).
- **In-place accumulators:** `lift[update]()` also accepts `def(mut acc: T, x: T)`
  so integer folds can reuse a single accumulator buffer.
- **Errors & purity:** Callbacks must be pure (aside from the in-place
  accumulator). A failing element reports its logical index and leaves no
  partial output.

## Reductions

Choose the reduction that matches the calculation.

- **Exact:** `Integer` and `Rational` `sum`, `prod`, and `dot` stay exact.
- **Rounded once:** `Float` and `Complex` `sum`, `dot`, and `vdot` keep exact
  intermediates and round only the final result. Use
  [ordered reductions](#ordered-reductions) if you explicitly want step-by-step
  rounding.
- **Extrema:** `min`, `max`, `argmin`, and `argmax` compare `Integer`,
  `Rational`, and `Float` values exactly. The first extreme wins, and `Float`
  NaNs propagate. `min` and `max` also enclose real `Ball` batches. `Complex`
  values are unordered.
- **Sparse batches:** `SparseBatch` supports `sum`, `sum_sequential`,
  `sum_tree`, `mean`, `variance`, `mean_variance`, `stddev`, `rms`, `norm`,
  `logsumexp`, `prod`, `min`, `max`, `argmin`, and `argmax`, preserving sparse
  storage when `axis=` is set. See the
  [sparse reduction table](batch.md#sparse-reductions).

See [Exact totals and weights](../tutorial/rationals.md#exact-totals-and-weights)
for a rational example, or the
[reduction architecture](../architecture/reductions.md) for the lane driver.

### Mean and variance

Use `mean_variance(xs, axis=1, ddof=1)` to get the mean and sample
variance of each row in one pass. If you need just one result, use
[`mean`](batch.md#mean) or [`variance`](batch.md#variance). The variance
uses the exact mean even when the returned mean is rounded.

| Input | Mean | Variance |
|---|---|---|
| `Integer` or `Rational` | Exact `Rational` | Exact `Rational` |
| `Float` | `Float` | `Float` |
| `Complex` | `Complex` | Real `Float` based on squared magnitudes |

With no axis, each output is a scalar. An axis or list of axes returns
one result per lane in a batch of the same storage kind. Use
`keepdims=True` with `axis` to keep reduced dimensions at length one.
An empty list of axes treats each element as a separate lane.

The divisor is `n - ddof`, where `n` is the number of elements in a lane.
The default `ddof=0` gives population variance. Use `ddof=1` for sample
variance. Negative `ddof`, empty lanes and lanes with `n <= ddof` raise
an error. If the kept axes contain no positions, the output is empty.

For `Float` and `Complex`, you can set `context` for either call form.
Each result rounds once. Without a context, formats merge within each
lane as for `sum`. Complex variance uses the merged component format or
the real part of an explicit `ComplexContext`. Exact inputs take no
context. An infinite observation makes variance invalid. NaNs propagate.

See [Exact totals and weights](../tutorial/rationals.md#exact-totals-and-weights)
for a complete example and [Statistical reductions](../architecture/reductions.md#statistical-reductions)
for the algorithm.

### Standard deviation, RMS and norm

These functions return a real `Float` for each lane. They accept the same
`axis` and `keepdims` options as [`mean`](#mean-and-variance). For complex
values, each squared magnitude includes both components.

| Call | Quantity | Empty lane |
|---|---|---|
| [`stddev(xs, ddof=0)`](batch.md#stddev) | Square root of the exact variance | Raises |
| [`rms(xs)`](batch.md#rms) | Square root of the mean of the squared magnitudes | Raises |
| [`norm(xs)`](batch.md#norm) | Square root of the sum of the squared magnitudes | Positive zero |

Use `stddev(xs, ddof=1)` for the sample standard deviation. Use
`norm(xs, axis=-1)` for the Euclidean length of each row. With no axis,
`norm` treats a matrix as one vector, giving its Frobenius norm.

For `Integer` or `Rational` inputs, pass an `ArithmeticContext`, as
in `norm(xs, context=ArithmeticContext())`. For `Float` or `Complex`
inputs, the output uses the merged format by default. A `ComplexContext`
selects its real component. The square root rounds once. For example,
`stddev` can give an exact result even if the variance would overflow
the chosen format.

An infinite input makes `stddev` invalid. For `rms` and `norm`, an infinite
component gives positive infinity even if another component is NaN.
Otherwise, NaNs propagate.

### Float sum { #float-sum }

`sum(values)` adds all selected values exactly before rounding once. Large
canceling terms won't overflow prematurely, small residuals survive, and finite
sums don't depend on order.

<!-- example: docs/examples/float_sum.mojo -->

Without a `context=`, the result uses the widest precision among selected
elements (exponent bounds must match); an empty sum returns `+0.0` in the
batch's default format. NaNs propagate, opposite infinities give NaN (invalid),
and traps fire on the final result.

### Float dot { #float-dot }

`dot(a, b)` sums exact pairwise products and rounds once. You can pair a `Float`
batch with a `Float`, `Integer`, or `Rational` batch of the same length—exact
weights aren't rounded before multiplication.

<!-- example: docs/examples/float_dot.mojo -->

### Complex sum { #complex-sum }

Complex `sum` accumulates real and imaginary parts separately and rounds each
once. Pass an `ArithmeticContext` for shared settings or a `ComplexContext` for
separate real/imaginary settings.

<!-- example: docs/examples/complex_sum.mojo -->

### Complex dot products { #complex-dot-products }

`dot(a, b)` sums unconjugated products; `vdot(a, b)` conjugates the first
operand (so `vdot(v, v)` sums squared magnitudes). Cross terms stay exact until
each final component rounds. On real batches, `vdot` behaves identically to
`dot`.

<!-- example: docs/examples/complex_dot.mojo -->

### Ordered reductions { #ordered-reductions }

When your algorithm specifically requires rounding at every step:

- **`sum_sequential`** adds elements in logical order, rounding each addition.
- **`sum_tree`** sums adjacent pairs in a fixed tree, rounding each internal node.
- **`dot_sequential`** rounds each product and each running addition in order.

Traps fire at the first step that triggers them.

<!-- example: docs/examples/ordered_reductions.mojo -->

<!-- example: docs/examples/complex_ordered_reductions.mojo -->
