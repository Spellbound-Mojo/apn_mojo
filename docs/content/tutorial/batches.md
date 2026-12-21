# Batches and selections

## Construct a batch

Use [`Batch[T]`](../reference/batch.md) to work with many integers, rationals,
floats, complex numbers, or balls at once. Start with a vector of integers:
`Batch[Integer]()` is empty, `Batch[Integer](items)` accepts a `List[Integer]`, and
`Batch[Integer].from_native([1, 2, 3])` converts native integers.
`from_iterable(range(4))` consumes a finite iterable.

Integer batches print as lists of decimal values, with `[]` for an empty
batch. Arithmetic operators work element by element. Both `values + 3` and
`values + Batch[Integer]([3])` add three to each entry. For two vectors,
the lengths must match or one of them must be one.

## Sparse batches with a fill value

Use `SparseBatch[T]` when many elements have the same representation.
Supply the shape, a fill and the exceptions in strictly increasing flat
row-major order. The exceptions hold actual values, so a zero can be
explicit. To compress an existing batch or a view, use
`SparseBatch[Float].from_dense(xs, fill=Float(0))`.

Import `exp` from `apn_mojo` and call `exp(value=x)` just as you would for
a scalar or dense input. A zero fill becomes one. For exact inputs to a
rounded function, supply the output context as in `sin(value=x, context=c)`.
You can combine scalars and sparse batches in any mapped operand position.
For example, `subtract(left=one, right=x)` computes one minus each value.

A pure unary callback passed to `sparse_map` can return a number, a pair of
numbers of one family, or a Boolean. A pair produces two sparse batches,
each with its own fill and exceptions. A predicate such as `x.is_zero()`
returns a `SparseMask`. Its indices identify positions opposite to its Boolean
fill. Negation with `~` shares those indices, and `count()`, `any()` and
`all()` account for implicit positions without expanding them.

<!-- example: docs/examples/batch_sparse.mojo -->

A single index selects a flat element. Multiple indices select a coordinate.
Use `stored_count()` to count exceptions and `size()` to count all positions.
`fill_value()` is empty when there are no implicit positions. The mapping
skips unused fills, even if the function would raise on that value.
Compression distinguishes positive and negative zero and preserves each
element's precision.

### Sparse views

In the example, `x.transpose().at(0, 7)` selects column 7. The result has a
million positions and one stored value. You can also select the column
directly with `x.at(1, 7)` to skip reordering the other columns.

Both `SparseBatch` and `SparseMask` support the same views. Use
`x.slice(1, step=-1)` to reverse the columns of each row, or `x[::-1]`
to reverse the entire row-major sequence into a vector. Use
`x.reshape([x.size()])` to flatten while sharing the stored positions.
Numeric views keep the original values alive, even for a small slice.

If you repeatedly read individual positions, try
`fast = x.with_lookup_index()` **after** selecting the view. It adds a
bitmap only when it fits within the space of the flat indices. The
trillion-element example stays on binary search. Mapping and reductions
already walk the sorted exceptions and need no extra index.

### Combining sparse batches

Use the named math functions for sparse arithmetic. For example,
`add(matrix, row)` broadcasts a sparse row across a sparse matrix. The
result keeps its sparse storage. Each trailing axis must match or have
length one. Wherever all inputs are implicit, the result uses the scalar
function applied to their fills. If the exceptions cover every position,
the function never evaluates that combination of fills.

A single exception can repeat many times. Automatic broadcasting allows
up to 1,000,000 **additional** stored positions across all operands, counted
before overlaps and cancellations. A repeated fill costs no positions.
For larger expansions, first call `row.broadcast_to(matrix.shape(),
max_stored=limit)`. This explicit limit counts **all** stored positions in
the expanded operand. Check that the result and intermediate storage fit
in memory before choosing a large limit.

To combine dense and sparse inputs, choose the output storage explicitly.
For a dense result, convert the sparse input with `to_dense(max_elements=limit)`.
For a sparse result, compress the dense input with
`SparseBatch[Float].from_dense(xs, fill=Float(0))` or the corresponding
element family. Choose a fill common to many positions. A rank-zero dense
batch still counts as a batch.

### Reducing sparse batches

Import the reduction from `apn_mojo`. For a sparse matrix `x`, `sum(x)`
returns a number. `sum(x, axis=1)` returns a sparse vector of row totals.
If a row has no exceptions, its total is the sum of a whole row of fills.
All such rows share one result. Use `keepdims=True` to retain reduced axes
with length one. Reducing every axis explicitly with the default
`keepdims=False` returns a rank-zero sparse batch. Use `[()]` to read its value.

Use `x[mask]` with an equal-shape `SparseMask` to select a flat sparse
vector in row-major order. For example, `sum(x[x.is_finite()])` sums just
the finite elements of a Float batch. Either Boolean fill works. Masks do
not broadcast. Convert a dense mask with `SparseMask.from_dense` first.

For Float and Complex values, `sum` rounds once. `sum_sequential` rounds
each addition in order, and `sum_tree` rounds each pair in a fixed tree.
For example, with three bits of precision, the values `[8, 1, 1, -8]`
give totals of 2, 0 and 1 respectively. A sequential sum may visit every
element when the accumulator keeps changing and rounding is required.
Even a short description of an exact product can represent a very large
number. The result still has to fit in memory.

## Snapshots and slicing

Indexing returns an independent value. Slices such as `values[:]`,
`values[::2]`, and `values[::-1]` share the stored elements but keep their
values when the original changes. A slice is itself a batch that you can
update; updating it does not change the original.

To change the original, assign through its slice: `values[::2] = 0`.

<!-- example: docs/examples/batches.mojo -->

## Conditional selection and masks

`values < 0` produces a `Mask`. Combine conditions with parentheses and
bitwise operators, such as `(values >= 0) & (values < 10)`. Use `.any()`,
`.all()`, or `.count()` to summarize a mask. Converting a mask to `Bool`
raises because it does not specify which of those decisions you want.

`values[mask]` collects the selected elements in logical order.
`values[mask] = 0` updates those elements. A batch used as the replacement
must have as many elements as the mask selects. Masks keep their bits when
the original numbers change; they do not rerun the comparison.

## Assignment and iteration

Index, slice, and mask assignments read the source before changing the
destination. This lets overlapping assignments such as
`values[1:] = values[:-1]` use the original values throughout. Assignments
keep the batch's shape.

You can update a whole batch with `values += 1`, or a selection with
`values[mask] += 1` or `values[1:3] *= 2`. A failed update leaves the
destination unchanged.

Iteration visits values in logical order using a snapshot of the sequence.
You can update the batch variable during iteration without changing that
snapshot. This guarantee does not cover concurrent mutation from multiple
threads. Use `to_list()` to collect APN elements in a Mojo list. For a list
of native numbers, use `to_native[dtype]()`; see [native output](#native-output).

## More dimensions and other number types

Rank and shape are runtime properties of `Batch[T]`. Higher-rank arithmetic
aligns trailing dimensions, which must match or have size one. Masks must
match the selected shape and do not broadcast. The
[batch reference](../reference/batch.md) covers reshaping, axes, and mapping
rows or columns with `vmap`.

`vmap[f]` applies scalar functions to every batch element family, and `lift[f]`
adds folds and outer products to binary functions. The
[vectorization tutorial](vectorization.md) walks through custom functions,
axes, shapes, and rounding choices.

## NumPy-style functions

If you know NumPy, `from apn_mojo import batch` gives you familiar calls such
as `batch.exp(xs)`, `batch.atan2(ys, xs)`, `batch.where(xs > 0, xs, zero)`,
`batch.zeros[Integer]([2, 3])`, and `batch.cumsum(xs, axis=1)`. The functions
reuse scalar arithmetic: Integer results stay exact, Float results round
once, and balls enclose their results. Elementwise arguments broadcast over
matching or size-one trailing dimensions, including one-element vectors.
A scalar is shared by every element. The same math functions are available
at the package root, so `exp(xs)` and `batch.exp(xs)` use the same mapper.

<!-- example: docs/examples/batch_functions.mojo -->

The [batch reference](../reference/batch.md#numpy-style-functions) lists the
functions and their rules. Integer, rational, float, and complex batches also
provide arithmetic operators, built-in reductions, and JSON. For ball and
complex ball batches, use the NumPy-style functions or map functions from
`apn_mojo.ball` and `apn_mojo.complex_ball` with `vmap` or `lift`. See
[Ball](../reference/ball.md) and [ComplexBall](../reference/complex_ball.md).

## Native output

`values.to_native[DType.float64]()` returns a flat `List[Float64]` in
row-major order. Keep `values.shape()` alongside it to retain dimensions.
Floating-point output rounds each element once; integer output requires
exact whole numbers in range. `to_list()` instead keeps the APN types and
their precision. The [native conversion example](../reference/batch.md#native-values)
also covers fixed-size Mojo arrays, complex components, and Ball midpoints.

## Choose the thread count

Import `set_num_threads` and `get_num_threads` from `apn_mojo`, or set
`APN_MOJO_NUM_THREADS` before starting the program. The count includes the
calling thread; use `1` to keep all work on it. Short operations may run on
the caller even with a larger configured count. See the
[thread example and defaults](../reference/batch.md#threads).
