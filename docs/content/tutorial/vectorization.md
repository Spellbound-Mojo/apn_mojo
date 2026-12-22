# Vectorization with vmap and lift

Write a calculation once for a single value (or a single row), then scale it
across whole arrays with `vmap`. When you have a binary function and want
reductions, running scans, outer products, or broadcasting calls, wrap it with
`lift`. Both keep your scalar function's exactness, rounding, and error checks.

## Pick the right tool

| What you want to do | Use |
|---|---|
| Run a built-in math function like `exp` on a batch | `exp(values)` or `batch.exp(values)` |
| Run your own scalar or slice function across an axis | `vmap[f](...)` |
| Turn a binary function into reduce, accumulate, outer, or broadcast | `lift[f](...)` |
| Compute standard sums, products, or dot products | `sum`, `prod`, `dot`, `vdot` |

Here "vectorization" means lifting a scalar or slice calculation across array
axes (and scaling long work across CPU threads)—arbitrary-precision numbers
don't get packed into fixed-width hardware SIMD lanes.

## Start with one scalar function

This example defines `squared_distance` once, then reuses it on a single value,
a vector of positions, and every position–center pair:

<!-- example: docs/examples/vectorization.mojo -->

In `vmap[squared_distance](in_axes=(0, None))`, brackets pass the function at
compile time; the first call sets up the mapping, and the second passes data.
Axis `0` maps over `positions`, while `None` shares `center` across every call
(you can share whole batches with `None` too).

Pass runtime settings as arguments instead of capturing local variables in a
closure. Wrap native variables like `Int` in the library type you want (such as
`Integer(center)`); integer literals stay exact automatically.

When passing a library function to `vmap` or `lift`, pick its single-family
version—like `integer.add` or `float.sqrt`—not the overloaded root `apn_mojo.add`.

## Map rows or columns

Mapping removes the mapped axis from what your function receives: for a `[2, 3]`
matrix, `in_axes=0` passes two rows of shape `[3]`, while `in_axes=1` passes
three columns of shape `[2]`. That's why `row_total` takes a `Batch[Integer]`
and returns a scalar `Integer`.

To reach individual elements of a higher-rank batch with a scalar function, nest
mappings (see [Composing mappings](../reference/batch.md#composing-mappings)).
For built-in elementwise math at any rank, `batch.*` handles it directly.

`out_axes` chooses where the mapped axis lands in the output. Returning `Bool`
produces a `Mask`, and returning a flat tuple produces a tuple of batches. For
empty inputs whose callback returns a batch, pass `out_shape=` so the result
shape is known (see
[Rows, columns and tensor results](../reference/batch.md#rows-columns-and-tensor-results)).

## Combine values with lift

Wrapping a binary function with `var op = lift[f](...)` gives you four tools:

| Call | What it does |
|---|---|
| `op.reduce(values, axis=None)` | Fold every element into one scalar |
| `op.reduce(values, axis=0)` | Fold along axis `0` (default) or a list of axes |
| `op.accumulate(values, axis=0)` | Running prefixes along one axis |
| `op.outer(a, b)` | All pairs, with shape `a.shape() + b.shape()` |
| `op(a, b)` | Elementwise broadcast call across compatible shapes |

Pass `keepdims=True` to keep reduced axes as size `1`. Empty reductions need
either `identity=` on `lift` or `initial=` on `reduce`.

Set `associative=True` when `f(f(a, b), c) == f(a, f(b, c))` holds (like exact
integer addition) so long reductions can split chunks across threads while
keeping operand order intact. Leave `associative=False` for subtraction and
other order-sensitive operations.

## Keep the shape rules separate

`vmap` pairs elements along mapped axes, so mapped axes must have equal lengths
(a length-1 vector does *not* broadcast in `vmap`—pass a scalar instead). By
contrast, operators (`+`, `*`), elementwise `batch.*` calls, and direct `lift`
calls broadcast trailing dimensions of size `1`:

<!-- example: docs/examples/batch_broadcasting.mojo -->

Selection masks must match the selected shape; `batch.where` broadcasts `a` and
`b` to the mask's shape, not the mask itself.

## Choose how a fold rounds

`Integer` and `Rational` folds stay exact. `Float` and `Complex` `reduce` and
`accumulate` keep intermediate values exact by default and round each returned
result once using `context=` (great for sums and products; intermediates like
`1/3` that aren't finite binary fractions raise instead of silently rounding).

Mixed exact inputs stay exact until your callback runs—so adding `Rational`
`1/3` and `2/3` yields exact `1` before the final rounding:

<!-- example: docs/examples/lift_inputs.mojo -->

Pass `lift[f](exact=False)` if you want rounding at every step (and leave
`associative=False`, since per-step rounding depends on grouping). `Ball` folds
always step through enclosures with `BallContext`. See the
[lifting reference](../reference/apn_mojo.md#lifting-binary-functions) for
in-place accumulators and full options.

## Keep mapped functions pure

Mapped functions must be pure—no printing, shared mutation, or random state—so
parallel execution matches sequential execution. If an element fails, the
executor discards partial output and reports the lowest failing logical index
(it may rerun that failing element to format its error).

See [Threads](../reference/batch.md#threads) and
[Pinned-compiler limits](../reference/batch.md#pinned-compiler-limits) for
parallelism and argument limits.

Next: [Errors and recovery](errors.md).
