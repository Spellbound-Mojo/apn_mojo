# Batches and execution

`Batch[T]` adds shape and layout to scalar values. Views share their storage,
and common executors handle mapping and reductions. This keeps the numerical
rules in scalar functions while the batch layer manages traversal and work
distribution. The [Batch reference](../reference/batch.md) defines public
behavior; private layouts and scheduling thresholds may change.

## Batch records

A batch holds a shared list of scalar elements, a shared layout descriptor
(shape, strides and offsets), and default format metadata where needed. Rank
and shape are runtime properties, so the same type represents rank-0 values,
vectors, matrices and higher-rank arrays.

Copying a batch shares its storage. An update installs a new value for the
destination without changing earlier copies or views. Each stored element is
a scalar handle of type `Integer`, `Rational`, `Float`, `Complex`, `Ball` or `ComplexBall`. Mapped
functions can borrow these handles directly and move results into output lists.
Float and Complex elements retain their own formats and special values.

Slicing, reversal, transposition, broadcasting and contiguous reshaping share
element storage and describe the new layout. Creating a view may allocate a
layout descriptor; it does not copy every scalar. Operations walk logical
indices through that layout, gathering values only where their implementation
needs a contiguous buffer. Internal interfaces that erase the element type use
`_ArrayData`, which carries a family tag, element storage, layout and formats.

### Construction from iterators

`batch/_iterator.mojo` consumes an iterator once. For each element, it calls
the family's converter, checks the next list size, runs any failure checkpoint,
and moves the converted value into the list. The tensor becomes available
only after the iterator finishes. An exception destroys the partial list.

Converters keep their own accepted types and diagnostics. Same-family values
move into storage; native integers keep their full width. Constructors still
handle batch shapes and default formats, including the unread part of a batch
iterator. Ball uses the same driver with a same-family converter.

### Element families

`batch/_families.mojo` lists the element families once. That list drives
the buffer variants in `_ArrayData`, runtime tag dispatch, and the types that
`vmap` can collect. Construction, views, indexing, mask selection, assignment,
iteration and printing share one implementation across the families.

Arithmetic operators, comparisons, JSON and conversions between families have
separate support requirements. Integer, Rational, Float and Complex provide
these operations; Ball provides container, mapping and lifting support.
Use scalar Ball functions through `vmap` or `lift` for ball arithmetic.

A scalar family declares `_BatchElement` and supplies a zero that needs no
heap storage. The mapper uses that zero for missing Optional results and for
slots whose tuple fields have been moved out. Functions accepting several
numeric families use an argument type implementing `_MapAdapter`; this keeps
the element conversion with the scalar function's interface.

To add a container family, add it to the family list, implement `_BatchElement`
and its zero, and register any new context type with `vmap`. Its function
argument type, if needed, implements `_MapAdapter`. Compile-time checks keep
the marker trait and family list consistent.

A `Mask` stores eight Boolean values per SIMD tile, one byte per value,
and a runtime shape. Masks require matching shapes,
never broadcast, and select values in logical row-major order. Views and owned
batches use the same public type, so selections such as `x[mask] += 1` and
`x[1:3] *= 2` use the same assignment rules.

Masks and numeric batches use the same checked shape product, transpose
calculation, and axis-selection plan. A Mask transpose gathers values from the
permuted layout. Axis selection uses the shared plan with a direct block gather,
avoiding temporary full layouts. Both operations produce fresh packed storage.
Mask-specific shape and permutation diagnostics stay at the Mask boundary.

The axis-selection plan accepts a validated shape. Selecting an empty axis
fails before computing a size. Otherwise, any empty axis remains in the result;
a nonempty result's dimension product cannot exceed the source product. This
lets the plan reuse the source's addressability guarantee.

## From a scalar function to a batch

The mathematical catalog in `scripts/math_api/catalog.py` describes each
operation's operands, non-broadcast controls, supported families and result
policy. The generated
declarations live in the package. For example, `sin(value=x)` resolves to a
family kernel for a scalar and forwards to `batch.sin(value=x)` for a batch.
The root and batch spellings share the same family selection and execution
code. A rank-zero batch keeps its shape and storage type.

For arithmetic, the catalog supplies the scalar kernels and the exact
Integer result type. The typed Mojo helper `_arithmetic` uses the promoted
family to choose a kernel. For example, division of two Integers calls the
Integer kernel even though it returns a Rational. The generated adapters
in `scripts/math_api/arity.py` bind two to four operands to the same
execution paths.

The mapper selects storage at compile time. Dense inputs use the broadcast
planner and the existing operators or `vmap`. With one `SparseBatch`, the
mapper binds the remaining scalar operands in their original positions.
For example, `subtract(left=one, right=x)` applies the scalar function
to `one` and each represented value of `x`, in that order. Controls such
as `context` and the degree of `rootn` are shared across calls.

### Sparse execution

A sparse batch stores its shape, a fill and sorted flat exceptions. The
indexed executor visits each stored value and inserts one call for the fill
at the first gap. This puts failures in logical order. Empty and fully
explicit inputs skip the fill entirely. The conversions in
`batch/_sparse_layout.mojo` translate between work indices and stored
slots for mapping, collection and error reporting. A failing call may be replayed to
recover its diagnostic, so custom callbacks must be pure.

Numeric maps stage at most 1 MiB of inline results per block. The same
executor handles every block. It tracks completed slots relative to the
block and passes absolute work indices to the kernel and error reporter.
The limit excludes heap storage owned by the numbers, the coordinate plan
and the output lists. A fully explicit input lets the collector reserve
the exact output length.

When every exception in the first scalar block survives pruning and the
value list has room for all input exceptions, the collector transfers
that list directly to the result. It removes the representative fill if
present and copies the retained positions in view order. When the fill
pushes just the last exception into a second block, the freed slot can
hold that exception. The collector appends its position only if the
exception survives pruning. Otherwise the slot stays spare.

If pruning begins partway through a block, the collector copies the known
surviving prefix once and resumes comparison after the first rejected
exception. The representative fill never counts as an exception.

For a scalar output spanning several blocks, a long prefix can survive
pruning intact. The collector takes ownership of these blocks and uses
the original indices until it knows how much space to reserve. Once
more than half the input exceptions survive, the full exception count
is a safe upper bound below twice the known output length. If pruning
starts sooner, the collector reserves just the usual power-of-two capacity
for the retained prefix. In either case it moves those values into the
final list once and collects subsequent blocks normally. During the move
the retained blocks and the destination allocation briefly coexist.

Usually the first block contains the fill. When a longer prefix of stored
positions precedes it, the mapper evaluates the pure fill callback first
and skips its slot later. This lets the collector prune the prefix as it
arrives. If the fill fails, the mapper checks the preceding blocks for an
earlier failure before reporting the fill error.

The collector drops results that match the output fill in representation.
This preserves differences such as the sign of zero. For a function such as
`sin_cos`, the executor computes each pair once and the collector builds
each result with its own fill and exceptions. A Boolean result uses a
`SparseMask` whose indices identify positions opposite to its fill.

### Sparse storage and views

`batch/_sparse_layout.mojo` manages the shape, sorted positions and first
gap for both sparse types. A numeric batch owns a separate immutable list
of scalar handles and its fill. The explicit constructor validates every
position and counts retained entries before reserving space for both lists.
This keeps spare capacity low when many supplied values match the fill.

Reshape shares the position list. A slice, selection or permutation that
changes positions builds new sorted indices. Numeric views pair each index
with a slot in the original payload, even after several transformations.
This keeps each read to one level of indirection. Masks need only the
indices. A nonempty numeric view can keep a large payload alive. Empty
views release the payload and retain any imported format metadata separately.
Leading-axis and flat selections find their range with two binary searches.
Negative flat slices visit the selected range backwards to emit sorted
positions in linear time. Other selections can scan all stored positions.

For repeated point reads, `with_lookup_index()` can add a presence bitmap
and the number of preceding exceptions per 64-bit word. A set bit's rank
gives the slot in the sorted indices. On a 64-bit host each block costs
16 bytes. The index is built only if that total fits within the coordinate
bytes, keeping space proportional to the number of exceptions. Fully
explicit batches use direct indexing. Mapping, alignment and reductions
continue to traverse the same sorted lists with or without a bitmap.

### Alignment and broadcasting

For multiple sparse operands, `batch/functions.mojo` merges shapes with
`_BroadcastPlan.merge` before checking the size. This lets a final empty
axis cancel an otherwise overflowing intermediate product. Before building
coordinate lists, `batch/_alignment.mojo` checks the total number of new
positions implied by broadcasting. A nonempty operand with `k` exceptions
contributes `k * (target_size / input_size - 1)` additional positions.
This count is independent of the numeric values.

The planner and `broadcast_to` share a cursor over the original sorted
exceptions. Each expanded axis tracks a group of exceptions with a common
coordinate prefix. A repeat returns to the group's first slot and adds
the output stride to the position. When the group finishes, the cursor
advances the next outer axis and resets the inner groups. It can skip
empty groups by computing the next group from the next stored index.

The cursor needs one record per expanded axis. Explicit expansion reserves
the checked output length and writes the positions and values directly.

When every sparse operand already has the output size and the same sorted
positions, the plan shares the first input's coordinates and first gap.
Operands that share the same coordinate owner need no scan. For separate
buffers the planner checks lengths and then compares the contiguous
integers in bulk. It uses the same bulk comparison when merging positions
into an intermediate union. The plan needs no merged index or slot rows when all
positions agree. The exception at ordinal `i` uses
slot `i` in each input view. Each view resolves its own slot to a value,
so a transpose can share the positions even if its value order differs.

Otherwise the planner merges incoming positions in row-major order. Each
distinct position needs one index and one slot per sparse operand. With
64-bit indices, a binary call uses 24 bytes per position. So does
`clip(x, 0, upper)` when only `x` and `upper` are sparse. Scalars stay in
the argument tuple. Both the planner and the scalar adapter count preceding
sparse arguments at compile time to find an operand's column.

A slot of `-1` selects the operand's fill. Other slots index the operand's
view, which resolves each slot to the original value. When the operand
already matches the union's sorted positions and needs no expansion,
the planner writes its column directly into the existing rows. Work and
storage scale with represented positions and rank, including broadcast
repetitions.

At the start of each block, the evaluator selects a slot reader for shared
positions or merged rows. Each reader uses the same executor and scalar
kernel. The reader knows its layout at compile time, so the inner loop
needs no layout test. Both layouts share first-gap handling, error replay,
output collection and pruning. Mixed dense and sparse arguments require
[explicit conversion](../tutorial/batches.md#combining-sparse-batches).

## Operator rules

Elementwise arithmetic, comparisons and updates call scalar kernels through
`batch/_parallel.mojo`. The arithmetic operators `+`, `-`, `*` and `/` and
numeric comparisons align trailing dimensions at every rank. Dimensions
must match or have size one. Broadcasting uses views over the input storage.
In-place updates preserve the destination shape.

Dense operators, dense elementwise `batch.*` functions and direct `lift` calls use
`_BroadcastPlan` in `batch/_layout.mojo`. The plan checks the final shape
and element count. Each input view retains its offset and uses a zero
stride on expanded axes. Equal vectors go straight to the flat kernel.
A kernel that needs a single strided run can still gather a view whose
positions do not form an arithmetic progression.

Explicit `vmap` pairs entries along mapped axes of equal extent. For a
rank-zero result, the elementwise adapter temporarily maps a single
element and restores the scalar shape. A lifted `outer` call concatenates
the two shapes and visits every pair.

Operators choose their result family with `_Sum` and `_Quotient`. Integer
division produces a Rational. Dot products use the same family rule as
multiplication, but keep exact products until the final rounding unless the
caller requests sequential evaluation. Rounded functions use `_Joint` to
combine the operand and context families. An enclosure needs a ball, and a
complex value needs both components. Tests check these decisions on public
expressions for all 16 ordered pairs of Integer, Rational, Float and Complex.

Mixed operations borrow their operands without first constructing a converted
batch. A shared scalar operand is prepared once and borrowed by each call.
Results follow logical row-major order, even when workers evaluate calls in
parallel. Operators do not fuse: `a * b + c` creates an intermediate product
batch. Mapping a scalar function that computes the whole expression avoids
that intermediate batch, while still allocating the output and any scalar
arithmetic temporaries.

## Mapping functions

`vmap[f]` maps a pure function with a supported signature. `f` is a compile-time
parameter, so worker threads call the function selected at compile time.
The [mapping reference](../reference/batch.md#mapping-functions) gives the
supported argument and result types.

- `in_axes` chooses an axis for each argument, or `None` to share it.
  `out_axes` chooses where to place the result's new dimension.
- Numeric results form batches, Bool results form masks, and batch results
  stack into a larger batch. The first result supplies any inferred shape.
- Flat tuples map field by field, with independent axis settings.
- `.vmap()` adds another mapping level.
- Empty mappings do not call the function on invented inputs. Supply
  `out_shape` when a returned batch's shape cannot otherwise be inferred.

Mapped functions borrow stored inputs and move results into output lists.
Measure mapping overhead against a scalar loop using the same values;
the result depends on the function, layout and batch size. See the
[benchmark guide](../contributing/benchmarks.md).

The signature wrappers share the `_Mapping` trait's nesting method. On the
general path, each wrapper provides a small callback that reads its arguments
in order. The shared `_execute` loop calls it, collects the result and advances
the logical position. This gives each signature the same failure coordinates.
Four-argument functions such as `hyp2f1` always use this path.

`_Source` holds traversal metadata. The reader or the original argument
keeps the input storage alive. `_LeafKind` distinguishes a number, batch,
Boolean or mask. At compile time, `_MappingResults` selects `_LeafResults`
for a single leaf or `_TupleResults` for a tuple. Both input and output
tuples use `_assemble`, which constructs fields in order and drops completed
fields if a later one fails. Mojo 1.3 requires a nonraising initializer for
the standard tuple constructor.

A callback returning an empty tuple still runs at every mapped position and
can fail. Empty mappings keep their existing shape-hint requirements. If a
later tuple field fails validation, earlier fields are discarded with it;
the caller receives a complete result or an error.

### Flat and general execution

The flat path handles numeric or Bool results, including flat tuples, when the
arguments and axes can be described by one plan. It supports transposed,
strided and reversed inputs, shared arguments, nonzero `in_axes`, and reordered
`out_axes`. The planner in `batch/mapping.mojo` resolves extents and strides at
each mapping level.

A flat run:

- reads a single strided run directly, or advances a cursor through a more
  general layout;
- passes a row or column argument as a view, using a remaining-axis layout
  prepared once per chunk;
- expands a flat tuple argument of up to three fields into argument slots;
- moves numeric results into lists and packs Bool results into masks;
- collects supported Optional results as a value batch and a validity mask,
  filling missing values with the family's zero;
- places output axes using views and sends sufficiently long work to the pool.

The general path runs on the calling thread. It handles batch results, Bool
or Mask arguments, tuple arguments with more than three fields, and mappings
using `axis_size` or `out_shape`. It also defines validation diagnostics: the
planner sends unsupported flat plans to this path, and both paths use the same
messages for equivalent failures.

For a Bool argument the reader indexes the original mask by logical offset.
An unmapped Mask shares its storage. A mapped Mask argument gathers just the
selected submask. The collector iterates over each returned mask directly,
so stacking results no longer allocates a Boolean list per returned mask.

## Lifting binary functions

`lift[f]` supplies broadcasting calls, `outer`, `reduce` and `accumulate` for
supported binary functions on every batch element family. It also supports Bool
functions on masks. Calls and outer products use the same `_FlatInput` readers
as flat `vmap` runs: matching elements are borrowed, and mixed operands go
through `_scalar_argument`. Scalar inputs have rank zero. Broadcasting and
outer products supply their own storage positions to those readers.

An `identity` supplies the result of an empty reduction when no `initial`
value is given. `associative=True` permits chunked reductions whose partials
combine in operand order; it does not require commutativity. The caller must
ensure that this regrouping preserves the function's result.

Float and Complex folds use exact working intermediates by default. A reduction
rounds its final result once. An accumulation rounds each output prefix once,
without feeding that rounded output into the next step. Intermediates must be
finite binary fractions: a result such as `1/3` or `sqrt(2)` raises because
it cannot be represented exactly. Pass
`exact=False` to round each step with the caller's context instead.

Same-family reductions retain their existing kernels. Mixed reductions and
accumulations share `_InputPart`. Its `_InputState` union distinguishes an
empty lane, a seed in the input family, an accumulated result and an identity.
An initial value starts an accumulation. An identity is returned unchanged
only for an empty selection without an initial value.

The first source operand stays exact until the first callback, including
when it is the only element of a parallel chunk.
Only a final singleton result or an emitted prefix converts that operand to
the result family. This prevents early rounding of Rational inputs. Float and
Complex adapters select exact working formats for callbacks, while the fold
tracks source formats separately for output rounding.

Ball folds call the scalar function at each step with `BallContext`. The
resulting enclosure becomes the next accumulator; there is no exact-working
Ball mode. `exact` affects only Float and Complex results. As with any lifted
function, callers must justify `associative=True` before allowing regrouping.

Functions with a context parameter receive the appropriate context through an
adapter. Plain functions are wrapped. Mask folds read Boolean values directly
from the input tiles. Accumulations write each lane contiguously and use the
lane plan to pack the prefixes in logical row-major order, even when the
accumulation axis is in the middle of a shape.

An in-place accumulator such as `lift[update]`, where `update` calls
`acc.__iadd__(x)`, can reuse Integer storage across steps. It may still need to
allocate when the result outgrows that storage.

## Shared elementwise execution

Flat `vmap` calls, lifted calls and outer products, and the Integer, Rational,
Float and Complex arithmetic runners use `_execute_values` in
`batch/_parallel.mojo`.
The executor checks the output allocation size, chooses the execution path,
stages results, and handles cleanup and failure replay. Existing indexed
kernels reach it through `_map_tensor`, `_map_values` or the sparse mapper.
Packed comparisons use the same executor with one mask tile per result.

Each frontend supplies two small contracts:

- An `_ElementKernel` owns one chunk's readers. It starts at a logical index
  and computes successive elements from a borrowed job. Flat mapping keeps
  its cursors and lent Float or Complex argument records here; lifted calls
  supply broadcasting or outer-product positions. An indexed arithmetic
  kernel needs no reader state.
- An `_ElementErrors` policy formats the failing index and the error raised
  by the scalar call. This preserves nested `vmap` coordinates, lifted
  coordinates, and each arithmetic family's messages.

Reader state belongs to a chunk, never to the shared job. The job outlives
every chunk and any replay. The pool receives an immutable pointer whose
origin keeps that borrow tied to the calling scope. Jobs need not be copyable,
and dispatch does not clone their plans or retained inputs. A failed parallel
run releases all written values
before the executor constructs a fresh kernel at the lowest failing index and
repeats that call. Both reader setup and scalar failures pass through the
frontend's error policy. A successful run transfers the complete output and
its ownership record to the caller.

Error policies borrow their shape metadata on the calling thread and build
coordinates only after a failure. They do not add a shape copy to successful
calls or travel to worker threads.

Each adapter owns shape checks, exact input conversion, output formats, and
scalar arithmetic. Complex format checks and the speculative stored-pair path
keep their error precedence. The executor leaves promotion and rounding to
these family rules.

This contract covers runs with one stored result per call, including flat tuple
results. General `vmap` result collectors still validate dynamic result shapes
on the calling thread. Reductions and accumulations keep their lane kernels:
their ordering and rounding rules differ from independent elementwise calls.
They share the worker pool and storage machinery below the executor.

## Parallel execution

`common/_threads.mojo` and `batch/_parallel.mojo` provide a persistent worker
pool whose default size follows usable physical cores, or a positive
`APN_MOJO_NUM_THREADS` setting. `set_num_threads` changes the participation
count, including the caller; growing the pool restarts the workers between
jobs. See [thread controls](../reference/batch.md#threads). Workers take chunks
through atomic counters and write results into separate slots. If several
calls fail, the executor reports the lowest failing logical index.

The failure counter has its own shared allocation, retained until all workers
finish. With an inline atomic field in the mutable slot record, a Mojo 1.1 run
could lose a worker's recorded failure: a lane wrote 997 of 1,000 outputs,
recorded its error, and the caller later read the no-error sentinel. Keeping
the atomic outside that record prevents an incomplete result from being
published and lets cleanup destroy only the outputs that were written.

Most runners consider the pool only for at least 64 elements; flat `vmap`
keeps its initial probe for shorter runs too. For eligible runs, the calling
thread times the first 16 elements. It sends chunks to workers when the
remaining work is estimated to take at least 100 µs. If the pool is busy,
including during a nested call, the calling thread continues the work.

Elementwise operations, reductions, flat mappings and unlimited batch JSON
writes can use the pool. Unlimited JSON reads parallelize numeric conversion
for Integer, Rational and sufficiently wide Float or Complex values. The
general mapping path and conversions with limits stay on the calling thread.

### Owner-affine memory release

Freeing an allocation on a different CPU can incur cache and allocator costs.
Parallel runs record which worker owns each chunk. When the last reference to
a large result (at least 1,024 elements) is released, its chunks return to
their owning workers for destruction. Multi-CPU measurements are included
in the full report linked from [Benchmark results](benchmark-results.md).

## Sharing and lifetime

Views retain the underlying element storage and a layout descriptor. Updating a
parent batch leaves existing views intact. Reversed, strided and transposed
views expose logical indices, which also determine serialization order and error
indices. Mask selections gather the selected handles into a new contiguous list.

These ownership rules protect saved values during ordinary updates. They do not
make concurrent mutation of the same batch variable safe.

Element readers use `_borrow_values` in `batch/_values.mojo` to obtain an
immutable `Span`. Storage, strided views, mapping readers and reduction lanes
share this access path. The span does not copy elements or acquire another
storage reference. Its origin is the reader that already retains the storage;
even the pointer used by a linear lifted fold is read-only and carries that
origin.

Shape and stride operations use `ImmSpan` and `MutSpan` with origins inferred
from their arrays or lists. Element reads through a retained owner still need
an explicit origin cast in `_borrow_values`. Mojo 1.3 tracks a list element's
interior origin separately from that of the enclosing owner. Each caller must keep the
list alive and leave its storage and borrowed elements unchanged until the
borrow ends. Mapping readers may advance their cursor or replace a converted
argument only after the callback returns. Their return types expose an
immutable borrow even though preparing the next argument mutates the reader.

A Float input can hold a Float run, a Complex component run, or a broadcast
scalar. Its `element` method borrows each representation through one private
helper that ties the reference to the input. This helper may only receive
values retained by that input; it handles the compiler's origin restriction
on optional payloads and component fields. Format inspection uses the same
borrow. The `value` method makes an owning copy when one is needed.

Float dot products use `_borrow_values` for native runs. Their pointers are
immutable and cannot outlive the input. The starting position includes the
selection offset, and the step combines the tensor and selection strides,
including negative strides. Callers must establish a nonempty native run
before requesting its starting pointer.

When a mapping lends a Float or Complex significand to an argument record,
it copies two words using the alignment of `Integer`. A significand inside
a batch element can have less alignment than a two-word SIMD vector.
The mapping clears the borrowed handle before destroying the record.

## Updates and transactional safety

An update checks shapes and indices, reads the original inputs, and builds
a private result. Overlapping assignments such as `x += x[::-1]` therefore
use the original values throughout. Scalar kernels check domains and normalize
results as they run. The wrapper replaces the destination only after every
step succeeds, preserving its shape and default formats.

A recoverable error discards the private result. The destination, earlier copies
and views keep their previous values. General arithmetic has no allocation quota;
conversion limits apply only to conversion calls.

## Reductions

Built-in reductions and `lift` share `batch/_lanes.mojo`. It traverses selected
axes and preserves dimensions when `keepdims=True`. The
[reductions chapter](reductions.md) explains exact accumulation, ordered
rounding and the arithmetic adapters.

## Resource boundaries

Live elements, spare capacity, layouts and retained views all consume memory.
`ConversionLimits` bounds newly requested storage within one conversion; it
does not cap retained batches, later arithmetic or execution time.
