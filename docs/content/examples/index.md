# Examples

Every example below is a complete, standalone Mojo program under
`docs/examples/`, compiled with `--Werror` and checked against recorded output
by `pixi run --locked docs-test`.

Run any example from the repository root (containing `pixi.toml`):

```sh
pixi run --locked mojo run -I src docs/examples/<name>.mojo
```

## Getting started

| Example | What it shows | Where it's explained |
|---|---|---|
| `quickstart.mojo` | Exact integers and fractions, high-precision floats, and complex numbers | [Welcome: First program](../index.md#first-program) |
| `first_integer.mojo` | Minimal complete program: one exact `Integer` calculation | [Installation: Work from a checkout](../start/installation.md#work-from-a-checkout) |
| `batch_quickstart.mojo` | Elementwise 256-bit square roots and a single-rounded sum | [Welcome: Batches, mapping, and reductions](../index.md#batches-mapping-and-reductions) |
| `integer_values.mojo` | Integer arithmetic and floor/trunc/Euclid division | [Integer values](../tutorial/integers.md#arithmetic-and-division) |
| `integer_tour.mojo` | Full tour of `Integer`: text, JSON, limits, division, functions, and batches | [apn_mojo.integer: A tour of Integer](../reference/integer.md#a-tour-of-integer) |
| `recovery.mojo` | Catching an error and keeping the destination untouched | [Errors and recovery](../tutorial/errors.md#read-the-remedy) |
| `typed_recovery.mojo` | Inspecting typed `ConversionError` and `ShapeError` fields | [Errors and recovery](../tutorial/errors.md#inspect-a-typed-error) |
| `conversion.mojo` | Decimal text, lossless JSON, and `ConversionLimits` | [Text and JSON](../tutorial/conversion.md#keep-every-digit-in-storage) |

## Integer functions

| Example | What it shows | Where it's explained |
|---|---|---|
| `functions.mojo` | `gcd`, `lcm`, `isqrt`, and `div_rem_floor` on scalars and batches | [apn_mojo.integer: Functions on batches](../reference/integer.md#functions-on-batches) |
| `combinatorics.mojo` | Exact factorials and binomial coefficients without overflow | [Exact combinatorics](../guides/combinatorics.md) |
| `number_theory.mojo` | Modular powers/inverses, primality tests, factorization, and prime sieves | [apn_mojo.integer: Number theory](../reference/integer.md#number-theory) |

## Rationals

| Example | What it shows | Where it's explained |
|---|---|---|
| `rationals.mojo` | Exact fractions: construction, arithmetic, and signed powers | [Exact fractions](../tutorial/rationals.md) |
| `rational_input.mojo` | Exact decimal string parsing (`"0.1"` → `1/10`) | [Exact decimal input](../tutorial/rationals.md#exact-decimal-input) |
| `rational_batches.mojo` | Batches of fractions, snapshots, and masked selections | [Batches of fractions](../tutorial/rationals.md#batches-of-fractions) |
| `rational_batch_math.mojo` | Exact elementwise batch arithmetic and broadcasting | [Exact batch calculations](../tutorial/rationals.md#exact-batch-calculations) |
| `rational_reductions.mojo` | Exact totals and weighted averages with `sum` and `dot` | [Exact totals and weights](../tutorial/rationals.md#exact-totals-and-weights) |
| `rational_batch_powers.mojo` | Rounding batches to integers and signed powers | [Rounding and signed powers](../tutorial/rationals.md#rounding-and-signed-powers) |
| `rational_batch_updates.mojo` | Transactional compound updates on rational batches | [Updating exact quantities](../tutorial/rationals.md#updating-exact-quantities) |
| `rational_batch_json.mojo` | Lossless JSON serialization for rational batches | [Saving exact batches](../tutorial/rationals.md#saving-exact-batches) |

## Floats

| Example | What it shows | Where it's explained |
|---|---|---|
| `float_values.mojo` | `FloatFormat`, precision bits, and shortest decimal printing | [Floats: Choose a format](../tutorial/floats.md#choose-a-format) |
| `float_formats.mojo` | Formats, rounding modes, and error traps | [apn_mojo.float: Formats, rounding and traps](../reference/float.md#formats-rounding-and-traps) |
| `float_arithmetic.mojo` | Single-rounded arithmetic with an explicit `ArithmeticContext` | [Floats: Arithmetic rounds once](../tutorial/floats.md#arithmetic-rounds-once) |
| `float_functions.mojo` | `sqrt`, `fma`, rounding to integers, and native export | [Floats: Functions](../tutorial/floats.md#functions) |
| `float_interchange.mojo` | Format-preserving `Float` JSON | [apn_mojo.float: Text and JSON](../reference/float.md#text-and-json) |
| `float_text.mojo` | Positional, scientific, and exact hexadecimal formatting | [Floats: Text input and formatting](../tutorial/floats.md#text-input-and-formatting) |
| `float_elementary.mojo` | Constants, `exp`/`expm1`, `log`/`log1p`, and trig functions | [Constants and elementary functions](../tutorial/floats.md#constants-and-elementary-functions) |
| `special_functions.mojo` | Gamma, beta, normal CDF/quantiles, and upper-tail probabilities | [Special functions](../tutorial/floats.md#special-functions) |
| `precision.mojo` | Avoiding cancellation and certifying 50 decimal digits | [Precision and accuracy](../guides/precision.md) |

## Complex numbers

| Example | What it shows | Where it's explained |
|---|---|---|
| `complex_values.mojo` | `Complex` values with independent real/imaginary formats | [Complex numbers: Values and components](../tutorial/complex.md#values-and-components) |
| `complex_arithmetic.mojo` | Component-wise single-rounded complex arithmetic | [Complex numbers: Arithmetic](../tutorial/complex.md#arithmetic) |
| `complex_functions.mojo` | Magnitudes, squared norms, and principal square roots | [Complex numbers: Magnitudes and square roots](../tutorial/complex.md#magnitudes-and-square-roots) |
| `complex_powers.mojo` | Arbitrary integer powers and phase cycling | [Complex numbers: Powers and phase cycling](../tutorial/complex.md#powers-and-phase-cycling) |
| `complex_interchange.mojo` | Complex text parsing and lossless JSON | [apn_mojo.complex: Text and JSON](../reference/complex.md#text-and-json) |
| `complex_elementary.mojo` | Complex exponentials, logarithms, and branch cuts | [Complex elementary functions](../tutorial/complex.md#elementary-functions) |
| `exact_complex_values.mojo` | Exact Gaussian rationals, `sqrt_exact`, JSON, and `to_complex` | [Keep complex fractions exact](../tutorial/complex.md#keep-complex-fractions-exact) |

## Interval bounds and certified calculus

| Example | What it shows | Where it's explained |
|---|---|---|
| `ball_values.mojo` | Measurement uncertainty, `BallOrder` comparisons, and `to_float_if_certain` | [Calculations with bounds](../tutorial/balls.md) |
| `complex_ball_values.mojo` | Complex rectangles, magnitude bounds, and branch cuts | [Rectangles in the complex plane](../tutorial/balls.md#rectangles-in-the-complex-plane) |
| `bracket_root.mojo` | Certified root bracketing with bisection and interval Newton | [apn_mojo.calculus: Enclose the positive square root of two](../reference/calculus.md#enclose-the-positive-square-root-of-two) |
| `integrate.mojo` | Certified Simpson quadrature with a fourth-derivative remainder | [apn_mojo.calculus: Bound a definite integral](../reference/calculus.md#bound-a-definite-integral) |
| `integrate_analytic.mojo` | Gauss–Legendre quadrature with an analytic modulus bound | [apn_mojo.calculus: Provide an analytic bound](../reference/calculus.md#supply-an-analytic-bound) |
| `integrate_breakpoints.mojo` | Splitting an integral cleanly at exact rational breakpoints | [apn_mojo.calculus: Split at a known kink](../reference/calculus.md#split-at-a-known-kink) |
| `integrate_endpoint.mojo` | Removing a square-root endpoint singularity by substitution | [apn_mojo.calculus: Remove a square-root singularity](../reference/calculus.md#remove-a-square-root-singularity) |

## Batches, sparse arrays, and vectorization

| Example | What it shows | Where it's explained |
|---|---|---|
| `batches.mojo` | Batch snapshots, slicing, mask selections, and updates | [Batches: Snapshots and slicing](../tutorial/batches.md#snapshots-and-slicing) |
| `batch_sparse.mojo` | `SparseBatch`, fill values, sparse views, and `sparse_map` | [Sparse batches with a fill value](../tutorial/batches.md#sparse-batches-with-a-fill-value) |
| `batch_functions.mojo` | NumPy-style constructors, broadcasting, `where`, and math | [NumPy-style functions](../tutorial/batches.md#numpy-style-functions) |
| `vectorization.mojo` | Custom scalar function mapped with `vmap` and folded with `lift` | [Vectorization with vmap and lift](../tutorial/vectorization.md) |
| `batch_broadcasting.mojo` | Shape rules across operators, `batch.*`, `vmap`, and `lift` | [Keep the shape rules separate](../tutorial/vectorization.md#keep-the-shape-rules-separate) |
| `batch_native.mojo` | Exporting native lists, fixed-size arrays, complex parts, and ball midpoints | [Native values](../reference/batch.md#native-values) |
| `batch_threads.mojo` | Setting thread counts with identical numerical results | [Threads](../reference/batch.md#threads) |
| `ranked_batches.mojo` | Higher-rank shapes, reshapes, and axis views | [Shapes and axis views](../reference/batch.md#shapes-and-axis-views) |
| `ranked_arithmetic.mojo` | Broadcasting arithmetic across ranks | [Higher-rank arithmetic](../reference/batch.md#higher-rank-arithmetic) |
| `vmap.mojo` | Mapping a scalar function over batches | [Mapping functions](../reference/batch.md#mapping-functions) |
| `vmap_tensors.mojo` | Mapping over rows and columns with batch results | [Rows, columns and tensor results](../reference/batch.md#rows-columns-and-tensor-results) |
| `vmap_structures.mojo` | Mapped functions returning flat tuples | [Tuple results](../reference/batch.md#tuple-results) |
| `vmap_composition.mojo` | Composing nested `vmap` calls | [Composing mappings](../reference/batch.md#composing-mappings) |
| `vmap_parallel.mojo` | Parallel mapping over a long batch | [Parallel mapping](../reference/batch.md#parallel-mapping) |
| `lift.mojo` | Lifting a binary function into `reduce`, `accumulate`, and `outer` | [Lifting binary functions](../reference/apn_mojo.md#lifting-binary-functions) |
| `lift_inputs.mojo` | Mixed exact inputs and `Ball` folds with `lift` | [Lifting binary functions](../reference/apn_mojo.md#lifting-binary-functions) |
| `float_batches.mojo` | `Batch[Float]` creation and per-element formats | [Float batches](../reference/batch.md#float-batches) |
| `float_batch_arithmetic.mojo` | Elementwise `Float` batch arithmetic | [Float batches](../reference/batch.md#float-batches) |
| `float_batch_powers.mojo` | Unary ops and integer powers on `Float` batches | [Unary operations and powers](../reference/batch.md#unary-operations-and-powers) |
| `float_batch_functions.mojo` | Strict `Float` batch functions and integer rounding | [Strict functions and integral conversion](../reference/batch.md#strict-functions-and-integral-conversion) |
| `float_batch_updates.mojo` | Transactional compound updates on `Float` batches | [Float compound updates](../reference/batch.md#float-compound-updates) |
| `float_batch_json.mojo` | Format-preserving `Float` batch JSON | [Float batch JSON](../reference/batch.md#float-batch-json) |
| `complex_batches.mojo` | `Batch[Complex]` creation and masks | [Complex batches](../reference/batch.md#complex-batches) |
| `complex_batch_arithmetic.mojo` | Elementwise `Complex` batch arithmetic | [Complex batches](../reference/batch.md#complex-batches) |
| `complex_batch_functions.mojo` | Complex batch magnitudes and square roots | [Complex batches](../reference/batch.md#complex-batches) |
| `complex_batch_updates.mojo` | Transactional compound updates on `Complex` batches | [Complex compound updates](../reference/batch.md#complex-compound-updates) |
| `complex_batch_json.mojo` | Format-preserving `Complex` batch JSON | [Complex batch JSON](../reference/batch.md#complex-batch-json) |

## Reductions

| Example | What it shows | Where it's explained |
|---|---|---|
| `totals.mojo` | Running counters and weighted totals with `sum`, `dot`, and `axpy` | [Counters and weighted totals](../guides/totals.md) |
| `logsumexp.mojo` | Overflow-safe `logsumexp` over extreme log weights | [apn_mojo: Working with log weights](../reference/apn_mojo.md#working-with-log-weights) |
| `float_sum.mojo` | Single-rounded `Float` sum | [Float sum](../reference/apn_mojo.md#float-sum) |
| `float_dot.mojo` | Single-rounded `Float` dot product with exact weights | [Float dot](../reference/apn_mojo.md#float-dot) |
| `complex_sum.mojo` | Component-wise single-rounded `Complex` sum | [Complex sum](../reference/apn_mojo.md#complex-sum) |
| `complex_dot.mojo` | Unconjugated `dot` and conjugated `vdot` on `Complex` batches | [Complex dot products](../reference/apn_mojo.md#complex-dot-products) |
| `ordered_reductions.mojo` | Step-by-step `sum_sequential`, `sum_tree`, and `dot_sequential` | [Ordered reductions](../reference/apn_mojo.md#ordered-reductions) |
| `complex_ordered_reductions.mojo` | Ordered reductions on `Complex` batches | [Ordered reductions](../reference/apn_mojo.md#ordered-reductions) |
