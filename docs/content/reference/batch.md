# apn_mojo.batch

Multidimensional arrays (`Batch[T]`, `SparseBatch[T]`), boolean masks (`Mask`,
`SparseMask`), `vmap`, `sparse_map`, and NumPy-style functions for `Integer`,
`Rational`, `Float`, `Complex`, `Ball`, and `ComplexBall`. Copies and views
have value semantics: changing one never mutates another.

Start with the [Batches tutorial](../tutorial/batches.md) and the
[Vectorization tutorial](../tutorial/vectorization.md); see
[`apn_mojo`](apn_mojo.md#lifting-binary-functions) for `lift`.

```text
from apn_mojo import Batch, SparseBatch, Mask, SparseMask, vmap, batch
```

## Quick lookup

| What you want to do | Use |
|---|---|
| **Dense & sparse containers** | [`Batch`](#Batch), [`SparseBatch`](#SparseBatch), [`Mask`](#Mask), [`SparseMask`](#SparseMask) |
| **Map your own functions** | [`vmap`](#vmap), [`sparse_map`](#sparse_map), [`lift`](apn_mojo.md#lift) |
| **Create & combine arrays** | [`zeros`](#zeros), [`ones`](#ones), [`full`](#full), [`arange`](#arange), [`linspace`](#linspace), [`concatenate`](#concatenate), [`stack`](#stack), [`where`](#where) |
| **Reduce & accumulate** | [`sum`](#sum), [`prod`](#prod), [`dot`](#dot), [`vdot`](#vdot), [`min`](#min), [`max`](#max), [`argmin`](#argmin), [`argmax`](#argmax), [`cumsum`](#cumsum), [`cumprod`](#cumprod) |
| **Check shapes before calling** | [`shape_size`](#shape_size), [`broadcast_shape`](#broadcast_shape) |
| **Probability and information** | [`logaddexp`](#logaddexp), [`log_expit`](#log_expit), [`logit`](#logit), [`entr`](#entr), [`kl_div`](#kl_div) ([full table](#api-probability-and-information)) |
| **Statistics** | [`mean`](#mean), [`variance`](#variance), [`mean_variance`](#mean_variance), [`stddev`](#stddev), [`rms`](#rms), [`norm`](#norm), [`logsumexp`](#logsumexp) |
| **Elementwise math** | [NumPy-style functions](#numpy-style-functions) & [Function reference](#api-functions) |
| **Export native arrays & control threads** | [Native values](#native-values), [Threads](#threads) |

## NumPy-style functions

Import `from apn_mojo import batch` for familiar array calls: `batch.exp(xs)`,
`batch.atan2(ys, xs)`, `batch.where(mask, a, b)`, `batch.zeros[Integer]([2, 3])`,
and `batch.linspace[Float](0, 1, 5, context=ctx)`. Every elementwise math
function in the first six rows below is also available directly from `apn_mojo`
(`exp(value=xs)` and `batch.exp(value=xs)` run the same implementation).

Use `value=` for unary math, `clip`, and `pow_int`, and `left=` / `right=` for
`add`, `subtract`, `multiply`, `divide`, `minimum`, and `maximum` (positional
calls work as usual).

A sparse batch of log odds with a zero fill becomes a sparse batch with
fill `0.5` under `expit`. Use `log_expit` when you need log probabilities.
The last line of this example keeps the small negative value at 100.

<!-- example: docs/examples/batch_functions.mojo -->

| Group | Functions |
|---|---|
| Arithmetic | `add`, `subtract`, `multiply`, `divide`, `reciprocal`, `maximum`, `minimum`, `clip`, `abs` |
| Powers and roots | `sqrt`, `pow`, `pow_int`, `rootn` |
| Elementary | `exp`, `expm1`, `exp2`, `log`, `log1p`, `log2`, `log10`, `sin`, `cos`, `tan`, `sin_cos`, `asin`, `acos`, `atan`, `atan2`, `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh` |
| Probability and information | `logaddexp`, `softplus`, `expit`, `log_expit`, `logit`, `xlogy`, `xlog1py`, `entr`, `rel_entr`, `kl_div` |
| Special | `gamma`, `gammaln`, `digamma`, `polygamma`, `beta`, `betaln`, `poch`, `erf`, `erfc`, `erfi`, `erfinv`, `ndtr`, `log_ndtr`, `ndtri`, `expi`, `sici`, `shichi`, `fresnel`, `lambertw`, `zeta`, `gammainc`, `gammaincc`, `betainc`, `hyp1f1`, `hyp2f1` |
| Integers and parts | `floor`, `ceil`, `trunc`, `round`, `comb`, `conjugate`, `real`, `imag`, `angle` |
| Selection | `where` |
| Constructors | `zeros`, `ones`, `full`, `arange`, `linspace` |
| Joining | `concatenate`, `stack` |
| Reductions | `sum`, `prod`, `min`, `max`, `argmin`, `argmax`, `dot`, `vdot`, `cumsum`, `cumprod` |

Key rules:

- **Families:** Integer/Rational inputs stay exact for arithmetic and produce
  correctly rounded `Float`s when you pass `context=`; `Complex`, `Ball`, and
  `ComplexBall` stay in their family.
- **Broadcasting:** Trailing dimensions must match or equal `1` (including
  length-1 vectors). Scalars and integer literals broadcast everywhere; wrap a
  native `Int` as `Integer(n)`. `where` broadcasts `a` and `b` to the mask's
  shape, while the mask itself does not broadcast.
- **Sparse storage:** Dense batches broadcast with dense batches, and sparse
  batches broadcast with sparse batches (convert explicitly to mix them).
  Automatic sparse expansion is capped at 1,000,000 extra stored exceptions; use
  `SparseBatch.broadcast_to(shape, max_stored=limit)` for larger expansions.
- **Exactness in ranges & scans:** `arange` and `linspace` compute each element
  exactly before rounding once, so drift never accumulates. `cumsum` and
  `cumprod` keep running `Float`/`Complex` values exact and round once per step.

## Shapes and axis views

Rank and shape are runtime properties of `Batch[T]`, so one type handles
rank-0 scalars, vectors, matrices, and higher-rank tensors (including zero-size
dimensions). Slices, axis views, transpositions, and compatible reshapes share
underlying storage while keeping value semantics—updating one batch never alters
any slice or copy. (To release a large backing buffer held by a small slice,
copy it with `Batch[T](slice.to_list())`.)

<!-- example: docs/examples/ranked_batches.mojo -->

## Higher-rank arithmetic

`Integer`, `Rational`, `Float`, and `Complex` batches support standard operators
(`+`, `-`, `*`, `/`, comparisons, compound updates) with NumPy-style trailing
broadcasting. `Ball` and `ComplexBall` batches use `batch.*` functions, `vmap`,
and `lift` instead of operators.

<!-- example: docs/examples/ranked_arithmetic.mojo -->

Watch the shape rules across interfaces:

| Interface | Vectors of length `n` and `1` (`n > 1`) |
|---|---|
| `+`, `-`, `*`, `/` and comparisons | Broadcasts to length `n` |
| Elementwise `batch.*` (e.g. `batch.add`, `batch.atan2`) | Broadcasts to length `n` |
| Direct `lift[f]()` call | Broadcasts to length `n` |
| `vmap` over both vector axes | Extent mismatch—pass a scalar instead |
| `dot` / `vdot` | Length mismatch |

Masks never broadcast—they must match the selected shape. Indexing/slice/mask
assignments read the source before writing, so overlapping assignments like
`values[1:] = values[:-1]` work safely, and any element failure leaves the
destination untouched.

## Sparse views and lookup

Both `SparseBatch[T]` and `SparseMask` support negative axes and indices without
densifying:

| Operation | What it returns |
|---|---|
| `x.reshape(shape)` | Same flat elements with a new shape (shares coordinates and lookup index). |
| `x.transpose()`, `x.transpose(axes)` | Reversed or permuted axes. |
| `x.at(axis, index)` | One slice with `axis` removed. |
| `x.slice(axis, start=None, stop=None, step=1)` | Same rank with Python slice bounds (zero step raises). |
| `x[start:stop:step]` | 1-D flat sparse slice. |
| `x.with_lookup_index()` | Snapshot with optional $O(1)$ bitmap lookup (when small enough). |

See [Sparse views](../tutorial/batches.md#sparse-views) for examples.

## Sparse reductions

| Function (from `apn_mojo`) | Supported element families | Empty lane |
|---|---|---|
| `sum`, `sum_sequential`, `sum_tree` | `Integer`, `Rational`, `Float`, `Complex` | Zero |
| `mean`, `variance`, `mean_variance`, `stddev`, `rms` | `Integer`, `Rational`, `Float`, `Complex` | Raises |
| `norm` | `Integer`, `Rational`, `Float`, `Complex` | Positive zero |
| `logsumexp` | `Integer`, `Rational`, `Float` | Negative infinity |
| `prod` | `Integer`, `Rational` | One |
| `min`, `max` | `Integer`, `Rational`, `Float`, `Ball` | Raises |
| `argmin`, `argmax` | `Integer`, `Rational`, `Float` | Raises |

Each output is a scalar when you omit `axis` and a `SparseBatch` when you
supply it. [`mean_variance`](#mean_variance) returns two outputs. Each
uses its own fill and stores only the exceptions to that fill. A nonzero
fill contributes once per implicit position. See the [statistical rules](apn_mojo.md#mean-and-variance)
for result types, contexts and degrees of freedom.

For [log weights](apn_mojo.md#working-with-log-weights), a fill of zero
means each implicit weight is one. Use a fill of negative infinity for
zero weight. `logsumexp` accounts for all implicit positions by count.

An equal-shape `SparseMask` selects a flat sparse vector with `x[mask]`. `dot`,
`cumsum`, `cumprod`, and `lift` require dense inputs. See
[Reducing sparse batches](../tutorial/batches.md#reducing-sparse-batches).

For both dense and sparse inputs, `sum`, `sum_sequential` and `sum_tree`
accept `context=` when you sum the whole batch. When you pass `axis=`,
the input determines the result format. Use `keepdims=True` with `axis=`
to retain the reduced dimensions at length one.

## Mapping functions

`vmap[f]()` lifts a pure Mojo function `f` (named `def` or capture-free lambda)
over batch axes. For library functions, pass the single-family version like
`apn_mojo.float.add` rather than the overloaded `apn_mojo.add`.

<!-- example: docs/examples/vmap.mojo -->

`in_axes` picks which axis to map per argument (default `0`; `None` shares the
argument across every call). Mapped axes must have equal lengths. Scalars are
shared automatically; wrap native `Int` variables as `Integer(n)` so wide
integer literals aren't silently narrowed. Forward `context=` whenever the mapped
function accepts it.

### Rows, columns and tensor results

Mapping an axis strips that axis from what `f` sees (`in_axes=0` passes rows of
a matrix; `in_axes=1` passes columns). `out_axes` places the mapped axis in the
result. Empty mappings that return batches need `out_shape=` so the result shape
is known.

<!-- example: docs/examples/vmap_tensors.mojo -->

### Tuple results

Functions can take or return flat tuples (with per-leaf `in_axes`). Supported
1- or 2-argument functions returning `Optional[T]` produce a `(Batch[T], Mask)`
pair (with zero placeholders where `None`). Nested tuple trees are not supported.

<!-- example: docs/examples/vmap_structures.mojo -->

### Composing mappings

Nest mappings with `.vmap(...)` or a list of axes—for example,
`vmap[f](in_axes=[0, 1])` matches `vmap[f](in_axes=0).vmap(in_axes=1)`.

<!-- example: docs/examples/vmap_composition.mojo -->

### Parallel mapping

Long eligible mappings automatically run on the worker thread pool, producing
the exact same values and lowest failing index as sequential execution. Because
a failed element may be re-evaluated to format its error message, mapped
functions must be pure.

Short runs, batch-returning callbacks, `Bool`/`Mask` inputs, tuples with more
than 3 leaves, and mappings using `axis_size` or `out_shape` stay on the calling
thread. See [execution](../architecture/batches.md#flat-and-general-execution).

<!-- example: docs/examples/vmap_parallel.mojo -->

### Pinned-compiler limits

`vmap` accepts one to four positional arguments or a single flat tuple.
For example, `vmap[float.hyp2f1]()(a, b, c, x)` maps all four inputs.
You can also pass `context=` if the function accepts it.
Result types must be supported batch element types, `Bool` (producing a
`Mask`), `Optional`, or flat tuples thereof.

## Native values

Use `to_list()` to keep APN element types, or `to_native[dtype]()` to export a
flat row-major `List` of native numbers (save `shape()` separately if
multidimensional):

- **Float targets (`float64`, `float32`, `float16`, `bfloat16`):** rounds each
  element once (native subnormals included, `rounding=` defaults to nearest-even).
  `Ball` batches export midpoints (discarding bounds).
- **Integer targets:** requires exact whole numbers in range (call
  `batch.floor`, `batch.ceil`, `batch.trunc`, or `batch.round` first if you want
  rounding).
- **Complex / ComplexBall batches:** extract `batch.real` and `batch.imag` first.

<!-- example: docs/examples/batch_native.mojo -->

## Export to Numax

With the [optional Numax adapter](https://github.com/Spellbound-Mojo/apn_mojo/tree/main/interop/numax),
import `to_numax` from `apn_numax`. For a matrix, use
`to_numax[DType.float64, 2](xs)`. The second parameter gives the number
of axes. The tensor keeps the dimensions of `xs`, even for a transposed
view. The adapter copies the data and uses the same conversion rules as
`to_native`. For a sparse input, set an explicit size limit with
`to_dense(max_elements=limit)` first.

## Threads

Long operations run across a POSIX thread pool with identical numerical results
to single-threaded execution. Control the thread count (calling thread included;
`1` runs everything on the caller) via `set_num_threads(n)` /
`get_num_threads()`, or set `APN_MOJO_NUM_THREADS` before launch:

```sh
APN_MOJO_NUM_THREADS=4 pixi run --locked mojo run -I src your_program.mojo
```

The default is one thread per usable physical core (respecting CPU affinity on
Linux). `set_num_threads` is process-wide and takes effect on the next
operation—call it outside mapped callbacks.

<!-- example: docs/examples/batch_threads.mojo -->

## Family batch guides & examples

### Rational batches

`Batch[Rational]` supports exact arithmetic, comparisons, reductions, and
versioned JSON (v1 for vectors, v2 with shape for higher ranks). See the
[Rational tutorial](../tutorial/rationals.md#batches-of-fractions).

### Float batches

Each `Float` element keeps its own format, while `Integer` and `Rational`
operands stay exact until final rounding.

<!-- example: docs/examples/float_batches.mojo -->

<!-- example: docs/examples/float_batch_arithmetic.mojo -->

#### Unary operations and powers

<!-- example: docs/examples/float_batch_powers.mojo -->

#### Strict functions and integral conversion

<!-- example: docs/examples/float_batch_functions.mojo -->

#### Float compound updates

<!-- example: docs/examples/float_batch_updates.mojo -->

#### Float batch JSON

<!-- example: docs/examples/float_batch_json.mojo -->

### Complex batches

Complex batch operations follow scalar rules and round each output component
once.

<!-- example: docs/examples/complex_batches.mojo -->

<!-- example: docs/examples/complex_batch_arithmetic.mojo -->

<!-- example: docs/examples/complex_batch_functions.mojo -->

#### Complex compound updates

<!-- example: docs/examples/complex_batch_updates.mojo -->

#### Complex batch JSON

<!-- example: docs/examples/complex_batch_json.mojo -->

## Masks

`Mask` stores shaped boolean values returned by comparisons or mapped
predicates. Masks snapshot their bits (changing numbers later does not change
the mask). Combine same-shaped masks with `&`, `|`, `^`, and `~`; test with
`.any()`, `.all()`, or `.count()` (direct conversion to `Bool` raises).

<!-- api: batch -->
