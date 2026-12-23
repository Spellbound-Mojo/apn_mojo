# Batches and selections

## Construct a batch

Use [`Batch[T]`](../reference/batch.md) to work on collections of integers,
rationals, floats, complex numbers, or balls at once. Start with a list,
native values, or any finite iterable:

- `Batch[Integer]()` creates an empty batch.
- `Batch[Integer](items)` wraps a `List[Integer]`.
- `Batch[Integer].from_native([1, 2, 3])` converts native integers.
- `Batch[Integer].from_iterable(range(4))` consumes a finite iterable.

Arithmetic operators run elementwise and broadcast scalars or length-1 vectors
(so both `values + 3` and `values + Batch[Integer]([3])` add 3 to every entry).

## Sparse batches with a fill value

When most entries share the same value (like `0.0`), use `SparseBatch[T]`. Pass
the shape, a `fill`, and the exception positions in strictly increasing flat
row-major order—or compress an existing dense batch with
`SparseBatch[Float].from_dense(xs, fill=Float(0))`.

Unified root math functions work identically on sparse batches: calling
`exp(value=x)` on a zero-filled sparse batch gives a one-filled sparse batch
without expanding implicit entries. For exact inputs going into a rounded
function, pass `context=`. You can also mix scalars and sparse batches freely,
such as `subtract(left=one, right=x)`.

Pass a pure unary callback to `sparse_map` to produce a sparse batch, a pair of
sparse batches, or a `SparseMask` (for example, `x.is_zero()`). `SparseMask`
stores only the positions that differ from its boolean fill, so `~mask`,
`count()`, `any()`, and `all()` all stay sparse.

<!-- example: docs/examples/batch_sparse.mojo -->

- Use `stored_count()` for explicit exceptions and `size()` for total elements.
- `fill_value()` is `None` when exceptions already fill every position (and
  mapping skips unused fills, even if the function would raise on that value).
- Compression distinguishes `-0.0` from `+0.0` and keeps each element's format.

### Sparse views

`x.transpose().at(0, 7)`—or directly `x.at(1, 7)`—picks out column 7 without
densifying a million-element matrix. Both `SparseBatch` and `SparseMask` support
`reshape`, `transpose`, `at`, `slice` (including negative steps like
`x.slice(1, step=-1)`), and 1-D slices like `x[::-1]`.

If you do many random point lookups on a view, call `x.with_lookup_index()`
*after* slicing to build a bitmap when it fits in the index budget (huge arrays
fall back to binary search; mapping and reductions walk sorted exceptions
directly).

### Combining sparse batches

Use named math functions like `add(matrix, row)` to broadcast sparse batches
together while staying sparse. Wherever all inputs are implicit, the function
runs once on their fills. Automatic sparse expansion caps extra exception
positions at 1,000,000 per call; for larger expansions, call
`row.broadcast_to(matrix.shape(), max_stored=limit)` explicitly.

To mix dense and sparse inputs, convert one explicitly—either
`to_dense(max_elements=limit)` for dense output or `SparseBatch[T].from_dense`
for sparse output.

### Reducing sparse batches

Import `sum`, `sum_sequential`, `sum_tree`, `prod`, `min`, `max`, `argmin`, or
`argmax` from `apn_mojo`. Omitting `axis` gives a scalar; passing `axis=` gives
a `SparseBatch` (rows with no exceptions all share a single computed fill
total). Use `x[mask]` with an equal-shape `SparseMask` to select a flat sparse
vector—for instance, `sum(x[x.is_finite()])`.

For [statistics](../reference/apn_mojo.md#mean-and-variance), use `mean`,
`variance`, or `mean_variance`. A constant row of threes has mean three
and variance zero. A row containing two and four has the same mean and
population variance one. With a fill of three, `mean_variance(x, axis=1)`
stores an exception for that second row only in the variance output.

`dot`, `cumsum`, `cumprod`, and `lift` require dense batches.

## Snapshots and slicing

Indexing returns an independent value. Slices (`values[:]`, `values[::2]`,
`values[::-1]`) share underlying element buffers under the hood, but behave like
independent snapshots—updating a slice variable never mutates the original.

To update the original batch in place, assign directly through its slice:
`values[::2] = 0`.

<!-- example: docs/examples/batches.mojo -->

## Conditional selection and masks

Comparisons like `values < 0` return a `Mask`. Combine masks with parentheses
and bitwise operators (`(values >= 0) & (values < 10)`), and summarize them with
`.any()`, `.all()`, or `.count()` (converting a `Mask` directly to `Bool`
raises because you need to say which summary you mean).

`values[mask]` gathers matching elements in logical order, and
`values[mask] = 0` updates them in place (replacement batches must match
`mask.count()`). Masks snapshot their bits and don't re-evaluate when numbers
change.

## Assignment and iteration

Slice, index, and mask assignments read the source before writing, so
overlapping updates like `values[1:] = values[:-1]` work safely. Compound
updates (`values += 1`, `values[mask] += 1`, `values[1:3] *= 2`) are
transactional—if any element fails, the destination stays untouched.

Iteration visits a snapshot of the batch in logical order, so updating the batch
variable inside a loop won't corrupt iteration (not for concurrent multi-thread
mutation). Use `to_list()` for a `List[T]` of APN elements, or
`to_native[dtype]()` for native numbers.

## More dimensions and other number types

Rank and shape are runtime properties of `Batch[T]`. Arithmetic broadcasts
compatible trailing dimensions, while masks always require matching shapes.
Use `vmap[f]` and `lift[f]` to apply your own functions across any family—see
[Vectorization with vmap and lift](vectorization.md).

## NumPy-style functions

`from apn_mojo import batch` gives you familiar array operations:
`batch.exp(xs)`, `batch.atan2(ys, xs)`, `batch.where(xs > 0, xs, zero)`,
`batch.zeros[Integer]([2, 3])`, and `batch.cumsum(xs, axis=1)`. Every
elementwise math function is also exported directly from `apn_mojo`.

<!-- example: docs/examples/batch_functions.mojo -->

See the [batch math table](../reference/batch.md#numpy-style-functions) for the
full list. For `Ball` and `ComplexBall` batches, use `batch.*` functions or
`vmap`/`lift` (they don't define arithmetic operators or batch JSON).

## Native output

`values.to_native[DType.float64]()` returns a flat row-major `List[Float64]`
(keep `values.shape()` alongside it for higher ranks). Floating-point export
rounds once per element; integer export requires exact whole numbers in range.
See [Native values](../reference/batch.md#native-values) for fixed-size arrays,
complex components, and `Ball` midpoints.

## Choose the thread count

Call `set_num_threads(n)` / `get_num_threads()` from `apn_mojo`, or set
`APN_MOJO_NUM_THREADS` before launch. The count includes the calling thread, so
`1` keeps all work single-threaded. Short workloads may stay serial even with a
higher count. See [Threads](../reference/batch.md#threads).

Next: [Vectorization with vmap and lift](vectorization.md).
