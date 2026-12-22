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
| **Probability and information** | [`logaddexp`](#logaddexp), [`log_expit`](#log_expit), [`logit`](#logit), [`entr`](#entr), [`kl_div`](#kl_div) ([full table](#api-probability-and-information)) |
| **Exact / single-rounded totals & dot products** | `sum`, `prod`, `dot`, `vdot`, `min`, `max`, `argmin`, `argmax` ([Reductions](#reductions)) |
| **Step-by-step rounded sums & dots** | [`sum_sequential`](#sum_sequential), [`sum_tree`](#sum_tree), [`dot_sequential`](#dot_sequential) |
| **Build custom reductions, scans & outer products** | [`lift`](#lift) ([Lifting binary functions](#lifting-binary-functions)) |
| **Scaled integer vector addition (`a * x + y`)** | [`axpy`](#axpy) |
| **Control worker threads** | [`set_num_threads`](#set_num_threads), [`get_num_threads`](#get_num_threads) |
| **Reproducible 64-bit hashes** | [`stable_hash`](#stable_hash) |
| **Import types & family tools** | [Re-exported from family packages](#api-reexports) |

## Working with log weights

Use `logaddexp(x, y)` to add two weights already stored as logarithms.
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

Reduction names follow NumPy:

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
  `sum_tree`, `prod`, `min`, `max`, `argmin`, and `argmax`, preserving sparse
  storage when `axis=` is set. See the
  [sparse reduction table](batch.md#sparse-reductions).

See [Exact totals and weights](../tutorial/rationals.md#exact-totals-and-weights)
for a rational example, or the
[reduction architecture](../architecture/reductions.md) for the lane driver.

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
