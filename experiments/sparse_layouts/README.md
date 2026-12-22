# Sparse layout measurements

Keep one sorted row-major representation for mapping, alignment and
reductions. For many individual reads, `x.with_lookup_index()` can add a
bitmap to a batch or mask. Use it on the final view. A reshape can reuse
the index, while filtering or permuting positions may drop it.

## Reproduce on Linux

From the repository root, choose a permitted, idle CPU. This command
uses the locked Pixi environment.

```bash
CPU=4 pixi run --locked bash experiments/sparse_layouts/bench.sh
```

To compare against the pre-view implementation, extract its source into
a separate directory. The script removes the view measurements from the
older driver and adapts its two private storage references.

```bash
mkdir -p build/sparse_layouts/stage5
git archive ec8f400 src | tar -xf - -C build/sparse_layouts/stage5
BASELINE_SRC=build/sparse_layouts/stage5/src CPU=4 \
  pixi run --locked bash experiments/sparse_layouts/bench.sh
```

Raw samples and summaries are under `build/sparse_layouts/`. The public
measurements time construction from prepared inputs, reading 8,192
positions and summing all elements. The driver checks the read checksum
and exact sum against a dense batch. For matrices it also checks a row,
reshape size and the sum after transpose. The coordinate-only experiment
compares flat binary search, compressed sparse rows (CSR), compressed
sparse columns (CSC) and a bitmap with a prefix count per 64 positions.
CSC ranks refer to column-major slots, so its checks use coordinates
and membership. These measurements exclude scalar access.

All shapes contain 65,536 small Integers with fill −1. Pattern 0 scatters
exceptions with a fixed permutation, pattern 1 fills a prefix of rows and
pattern 2 fills 8×8 tiles. Queries follow a separate permutation. The
matrix sweep includes 256×256, 16×4096 and 4096×16. Two sample densities
also include a vector and a 16×32×128 tensor. Times are medians of seven
samples following one warmup per case, with one APN worker and a pinned
CPU. Capacity counts allocated list elements only. It excludes headers,
shared scalar allocations, scratch buffers and allocator overhead.

## Results on one Linux x86-64 host

Mojo 1.3.0 (421b1046), `-O3 --fp-mode=contract=off`, Intel Core i9-9980HK.
The table uses 256×256 with scattered exceptions. The dense list is
1,024 KiB. The sparse capacity excludes the optional bitmap. A dash
means the implementation skipped the bitmap. The build columns compare
the public sparse constructor at `ec8f400` with the new constructor.
All other columns use the new implementation.

| Stored | Sparse KiB | Old build µs | Build µs | Dense read ns | Sparse read ns | Indexed read ns | Dense sum µs | Sparse sum µs |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 24 | 17.67 | 6.26 | 11.63 | 26.02 | — | 109.28 | 19.99 |
| 4096 | 96 | 69.17 | 24.66 | 12.44 | 35.36 | 9.61 | 111.47 | 76.25 |
| 8192 | 192 | 136.71 | 48.48 | 12.92 | 47.01 | 10.18 | 109.65 | 157.81 |
| 16384 | 384 | 267.75 | 119.87 | 14.67 | 52.86 | 11.85 | 111.53 | 342.14 |
| 40960 | 960 | 697.08 | 241.02 | 16.27 | 77.78 | 14.67 | 109.63 | 757.61 |
| 49152 | 1152 | 890.45 | 287.7 | 14.46 | 81.05 | 14.21 | 110.67 | 713.38 |
| 65536 | 1536 | 1105.76 | 384.89 | 12.09 | 9.91 | — | 112.3 | 518.5 |

- **Construction and capacity.** Validating and counting before reserving
  reduced capacity at 40,960 entries from 1,536 to 960 KiB. Each retained
  Integer uses a 16-byte handle and an 8-byte position, so the lists
  alone break even with dense storage at two thirds occupancy. Different
  scalar families and view metadata change the calculation.
- **Traversal.** Sparse sum won at 6.25% and dense sum won at 12.5%.
  For 25% occupancy, skipping an already ordered permutation reduced
  sparse sum from 378.80 to 342.14 µs. With the same stored count, a
  prefix of rows took 145.04 µs and tiles took 165.90 µs. Fewer separate
  fill runs help. Density alone is a poor rule for choosing storage.
- **Point reads.** Default lookup at 25% took 52.86 ns, close to the
  previous 52.44 ns. Building the bitmap took 28.09 µs and 16 KiB.
  At 11.85 ns per indexed read, the cost was recovered after roughly
  700 reads on this workload. A fully explicit input uses direct lookup.
- **Views.** At 25%, reshape took 0.21 µs, selecting a row 1.90 µs and
  transpose 151.22 µs. With the counting pass disabled in
  `_ordered_positions`, transpose took 765.72 µs. The counting pass
  uses at most one counter per stored entry. Wider matrices fall back
  to sorting. Summing the transposed view took 348.95 µs. Numeric views
  retain the input payload, and reordered entries use one additional
  slot index each.

## Storage decision

At 25% the coordinate-only search on the square matrix took 58.27 ns
for flat positions, 29.68 ns for CSR, 30.21 ns for CSC and 4.12 ns for
the bitmap. CSR and CSC each used about 130 KiB and took 92.41 and
112.59 µs respectively to build from sorted positions. Their relative
performance depended on shape. On 16×4096 CSR took 38.41 ns and CSC
21.50 ns. On 4096×16 CSR took 21.84 ns and CSC 39.87 ns.

The optional bitmap preserves flat order at every rank and needs no
alternate execution path. A 64-position block stores 8 bytes of bits
and an 8-byte prefix. Build it only if the blocks fit in the byte budget
of the existing flat indices. This bounds extra memory on very large
shapes. The measurements support this index for repeated point reads.
A workload dominated by row or column traversal would need its own
measurements before adding another persistent format.

## Reduction setup and traversal

To measure streaming against the last implementation that allocated
a segment for each exception and intervening fill, run the following
on a Linux host with an idle CPU. Adjust `CPU` to match its affinity mask.

```bash
mkdir -p build/sparse_runs/previous
git archive a4ba94a src | tar -xf - -C build/sparse_runs/previous
BASELINE_SRC=build/sparse_runs/previous/src CPU=2 pixi run --locked bash experiments/sparse_layouts/runs.sh
```

The [driver](runs.mojo) checks each result against a known total or a
dense reduction. It varies the length, number and placement of exceptions
in a Float vector. It also measures Integer sums over a 256×256 matrix,
including column reductions that require a permutation. Setup isolates the
construction of `_SparseRuns` from an existing lane plan. Each end-to-end
time includes setup. Bytes count the reserved capacities of the temporary
lane index, offset, and segment or permutation lists. They exclude input
storage, fixed-size objects and allocator overhead.

The [script](runs.sh) builds both versions at `-O3` and runs them in
opposite orders with one worker. Each median uses 14 timed calls after
discarding a warmup per run. The raw samples are in `build/sparse_runs/`.
Omit `BASELINE_SRC` to measure only the current package.

### Results on Colab

On Linux x86-64 with Mojo 1.3.0, the alternating vector contained
65,536 Float positions with fill 1 and 32,768 stored values of 2. Its
reserved temporary lists shrank from 2,097,176 bytes to 24 bytes.
The Integer matrix had the same exception pattern in row-major order,
with fill 2 and stored values of 9.

| Operation | Before | Streaming |
|---|---:|---:|
| Float lane setup | 400.27 µs | 1.01 µs |
| Float tree sum | 29.44 ms | 24.26 ms |
| Float sequential sum | 27.31 ms | 22.56 ms |
| Float round-once sum | 4.38 ms | 3.68 ms |
| Integer flat sum | 606 µs | 174 µs |
| Integer row sums | 607 µs | 278 µs |
| Integer column sums | 1,257 µs | 892 µs |

The tree now visits sorted runs in order and checks subtree boundaries
against the current run. Setup no longer builds the intervening gaps.
The benefit depends on the number and placement of exceptions. With no
exceptions the same length tree took 5.95 µs before and 5.93 µs after.
With one exception the sequential sum went from 2.62 to 2.68 µs. Treat
small changes at this scale as inconclusive. Column sums still pay for a
permutation when the input order differs from the requested traversal.

## Peak memory during sparse collection

Use Linux x86-64 with the locked Mojo 1.3.0 environment, GNU C++, Python
and an idle set of CPUs. The baseline is the last revision before
block collection. Both builds use the same [driver](collect.mojo).

```bash
out=build/collection
mkdir -p "$out/base"
git archive 38b6188 src | tar -xf - -C "$out/base"
bash experiments/sparse_layouts/collect.sh "$out/base/src" "$out/before"
bash experiments/sparse_layouts/collect.sh src "$out/after"
CPU=2 CPUS=0-3 python3 experiments/sparse_layouts/collect_report.py "$out/before" "$out/after"
```

### What the measurements cover

The [memory build](collect.cpp) counts bytes requested through the
executable's Mojo 1.3 aligned allocation calls. The linker redirects
these calls only in that executable. A single APN worker runs each case
twice. The report uses the second sample. Measurement starts after input
construction and ends with the result still alive. Peak includes staging,
list growth, the output and any coordinate plan. Retained bytes count
what remains live at the end of the call. These numbers exclude allocator
overhead, the stack and allocations internal to shared libraries. They
cannot predict process RSS. The two runtime symbols and their signatures
need rechecking when upgrading Mojo.

The timing binary has no allocation tracking. It runs old, new, new, old
at `-O3` with one and four APN workers. Each median uses 16 calls after
two warmups per run. The driver checks result sizes and selected values.
The report checks that retained result sizes match the baseline. Broadcast
plans need one index and one slot per sparse operand for each distinct
position. Matching inputs can share the existing positions. Each build
writes allocation samples to `bytes`. The report saves raw timings in
`after/timings`.

### Results on Colab with 131,072 exceptions

The Float input uses fill 1 and exceptions of −1. Identity keeps all
exceptions and absolute value drops them. The mixed case substitutes −2
every 64th exception. Pair cases return two absolute values or the input
and its absolute value. The first gap is either near the start or after
the last exception. Fully explicit inputs have no fill to prune against.
For broadcasting, 512 Integer exceptions in a 1×1024 row repeat over
256 rows. Adding an all-zero column retains them and multiplying drops
them. The alignment row measures just the coordinate planner.

| Case | Peak before (MiB) | Peak after (MiB) | Retained by both |
|---|---:|---:|---:|
| Scalar, all pruned | 9.00 | 1.00 | 272 B |
| Scalar, one in 64 retained | 9.23 | 1.23 | 0.16 MiB |
| Scalar, all retained | 23.50 | 15.50 | 10 MiB |
| Pair, all pruned, early or late gap | 18.00 | 1.00 | 544 B |
| Pair, only first component retained | 32.50 | 15.50 | 10 MiB |
| Pair, fully explicit | 42.50 | 21.00 | 20 MiB |
| Alignment alone | 7.00 | 7.00 | 5 MiB |
| Broadcast multiply | 7.00 | 7.00 | 224 B |
| Broadcast add | 11.00 | 10.00 | 3 MiB |

A block holds at most 1 MiB of inline numeric results. Each output prunes
against its own fill before the next block runs. The two output lists for
a fully explicit pair can reserve their final lengths up front. Broadcast
multiplication reaches its peak during alignment. Its 5 MiB plan overlaps
a 2 MiB list of expanded positions before the first scalar call.

The callbacks are deliberately cheap so that collection costs show up
in elapsed time. The table reports median milliseconds per call on the
same Colab instance.

| Case | 1 worker before | 1 worker after | 4 workers before | 4 workers after |
|---|---:|---:|---:|---:|
| Scalar, all pruned | 12.89 | 11.88 | 7.86 | 8.76 |
| Scalar, one in 64 retained | 16.60 | 15.42 | 10.76 | 10.48 |
| Scalar, all retained | 17.74 | 21.21 | 12.56 | 17.63 |
| Pair, all pruned, early gap | 23.65 | 21.36 | 16.11 | 17.42 |
| Pair, all pruned, late gap | 29.98 | 25.57 | 19.59 | 19.92 |
| Pair, only first component retained | 33.05 | 31.37 | 24.43 | 26.43 |
| Pair, fully explicit | 32.63 | 25.85 | 25.35 | 22.09 |
| Broadcast multiply | 6.94 | 6.99 | 3.92 | 4.13 |
| Broadcast add | 8.88 | 9.31 | 5.17 | 5.45 |

The 1 MiB limit favors low temporary memory. The identity callback with
all exceptions retained showed the largest slowdown, around 40% with
four workers. Each block requires another executor call and the growing
exception lists can still reallocate. At 64 exceptions the same callback
took 6.27 and 6.51 µs on one worker. At 4,096 it took 411 and 411 µs on
one worker and 380 and 450 µs on four. Both smaller cases fit in one
block, so repeated calls alone cannot explain the differences.

Trials with 2 and 4 MiB blocks and a collector that moved both components
in a single pass produced mixed timing results. The moving collector
helped fully explicit pairs but slowed broadcast operations. The selected
implementation keeps the two independent pruning passes per block.

## Retaining scalar results across blocks

The block measurements above compare `38b6188` with `c2725f4`. To reproduce
the follow-up, use `c2725f4` as the baseline in the same commands. The
`prefix` file in each build directory shows the effect of keeping the
first *k* exceptions and pruning the rest. Each line gives the case, *k*,
sample number, peak bytes, retained bytes and instrumented nanoseconds.
Use the separate timing binary for elapsed time.

An isolated four-worker identity map on 131,072 stored Floats spent
about 2 ms in the executor. Giving the collector the exact final capacity
in advance reduced the whole call from 10.60 to 6.60 ms. That control
knows the final count because it always returns its input.

The general collector takes ownership of whole blocks of retained scalar
values. It moves them into the output once a majority has survived or a
block contains a value that can be pruned. Subsequent blocks use ordinary
collection. The 1 MiB limit still applies to each newly evaluated block.
It excludes the retained prefix, which already belongs to the result.

On the same Colab runtime, peak allocation for the identity map fell from
15.50 to 15.00 MiB. Pruning all entries still peaked at 1.00 MiB and
keeping every 64th entry at 1.23 MiB. The 12 prefix cases retained exactly
the same number of bytes as before. A long retained prefix followed by
pruning can temporarily cost more. Keeping just the first 65,536 entries
increased the peak from 8.25 to 10.00 MiB during the move.

| Median ms per call | 1 worker before | 1 worker after | 4 workers before | 4 workers after |
|---|---:|---:|---:|---:|
| Scalar, all retained | 21.15 | 10.65 | 17.96 | 7.65 |
| Scalar, all pruned | 12.17 | 12.15 | 9.29 | 9.15 |
| Scalar, one in 64 retained | 15.99 | 15.99 | 11.09 | 11.44 |
| Broadcast add | 8.99 | 8.16 | 6.07 | 4.73 |

A separate comparison with the pre-block code at `38b6188` gave 12.47 ms
before and 7.63 ms after for the four-worker identity map.

## Streaming broadcast positions

Use `860b82c` as the baseline in the collection commands above. The
single-axis cases repeat the row from the previous experiment. The nested
cases repeat a 1×32×1×32 input over a 16×32×16×32 shape. All have 131,072
expanded exceptions. The two alignment measurements stop after planning.
The explicit case calls `broadcast_to` and retains the expanded batch.

| Case | Peak before (MiB) | Peak after (MiB) | 1 worker before (ms) | 1 worker after (ms) |
|---|---:|---:|---:|---:|
| Single-axis alignment | 7.00 | 5.00 | 1.99 | 1.44 |
| Nested alignment | 7.00 | 5.00 | 2.06 | 1.54 |
| Explicit nested expansion | 6.00 | 3.00 | 4.26 | 3.59 |
| Broadcast multiply | 7.00 | 6.00 | 9.26 | 8.44 |
| Broadcast add | 10.00 | 10.00 | 8.34 | 7.70 |

The cursor reads original slots in output order, so alignment no longer
needs a temporary 2 MiB list of repeated positions. The merged plan still
uses 5 MiB. When multiplication prunes everything, the peak now comes from
the plan and one 1 MiB result block. Addition retains all exceptions and
peaks later, when the result lists grow. Explicit expansion reserves its
known result size and writes directly into the output lists.

## Alignment storage by sparse operand count

Use `b24212a` as the baseline in the collection commands above. The same
driver measures both versions on Colab Linux x86-64 with locked Mojo
1.3.0. The additional cases align 64 or 131,072 exceptions at identical
even positions. Each row contains an index and one slot for each sparse
input. The old row always contained four slots. Scalars travel in the
call's argument tuple and need no per-position storage.

| Plan with 131,072 distinct positions | Previous MiB | MiB by argument count | MiB by sparse count |
|---|---:|---:|---:|
| Binary broadcast, including nested axes | 5 | 3 | 3 |
| Three sparse inputs | 5 | 4 | 4 |
| Two sparse inputs and one scalar | 5 | 4 | 3 |
| Four sparse inputs | 5 | 5 | 5 |
| Two sparse inputs and two scalars | 5 | 5 | 3 |

Counting all arguments reserves a slot for each scalar. In the experiment
that produced the middle set of measurements, the row width was the
number of arguments and the column was the argument's position. Dispatch
still used the actual number of sparse inputs.

In the selected version, the planner and the generated adapters count
only sparse operands at compile time. The adapters inline the slot reads
and the callback into the existing mapper. The extra specializations cost
code space in this driver. GNU `size -A` reported 395,960 and 412,952 bytes
for `.text`. After GNU `strip` the executable grew from 456,760 to 473,144
bytes (3.6%). The cost depends on which call signatures a program uses.

| End-to-end call, 131,072 positions | Peak MiB before → after | 1 worker ms before → after | 4 workers ms before → after |
|---|---:|---:|---:|
| Broadcast add, all retained | 10 → 8 | 7.53 → 4.46 | 4.08 → 2.95 |
| Broadcast multiply, all pruned | 6 → 4 | 8.52 → 5.33 | 5.74 → 4.59 |
| `clip(x, lower, upper)` | 10 → 9 | 8.07 → 4.54 | 4.15 → 3.01 |
| `clip(x, zero, upper)` with scalar zero | 10 → 8 | 7.65 → 4.11 | 3.88 → 2.45 |

Inlining explains much of the timing improvement. In a separate
one-worker comparison, applying only the inline annotations to the old
layout took broadcast addition from 7.45 to 4.95 ms. Compact rows alone
took 10.06 ms. Combining both changes took 4.52 ms. The twelve retained
prefix cases had unchanged peak and final sizes.

Four sparse inputs keep the same row width. In the combined driver,
planning them slowed from 1.72 to 1.89 ms with one worker. Across ten
alternating runs with five measured calls per run, the medians were
1.79 and 2.02 ms. Planning two sparse inputs and two scalars in the same
runs improved from 0.96 to 0.71 ms. A separate executable timing only
`_align((x, lower, upper, x))` on the same data gave 1.64 and 1.63 ms
over 500 measured calls per version. The slowdown in the combined
workload remains unexplained. These measurements cover planning only.

## Sharing equal coordinates

Use `7934264` as the baseline in the collection commands above. The
driver now also evaluates `hyp2f1(a, b, c, x)` with 1,024 exceptions
on four independently built inputs. It checks the stored result
`F(-1, 2; 4; 1/2) = 3/4` and the fill `F(-2, 1; 3; 0) = 1`. Measurements
here used High-RAM Colab Linux x86-64 and locked Mojo 1.3.0.

### Effect of preceding allocations

A separate one-worker experiment varied which plans immediately preceded
`_align((x, lower, upper, x))` on the 131,072-position inputs from
`_arities`. The first preceding plan was `_align((x, lower, upper))`,
the second was `_align((x, zero, upper))`. Only the four-input plan was
timed. Each median includes 100 calls across four runs in alternating
version order, with two warmups per run.

| Preceding plans | Fixed rows at `b24212a` (ms) | Compact rows at `7934264` (ms) | Shared positions (ms) |
|---|---:|---:|---:|
| Neither | 1.77 | 1.77 | 0.20 |
| Three sparse inputs | 1.78 | 1.83 | 0.19 |
| Two sparse inputs and one scalar | 1.71 | 1.85 | 0.20 |
| Both in sequence | 1.75 | 1.99 | 0.19 |

The order of preceding calls reproduced the previous slowdown. This
experiment cannot distinguish allocator effects from cache effects.
Sharing the positions removed the dependence on order in these runs.
The planner retains the first input's immutable coordinate storage and
uses the same ordinal in each view. This saves the index copy and the
whole table of slots. For these vectors the plan retained just 8 newly
allocated bytes for the shape and peaked at 16 bytes. Both counts
exclude the existing input storage.

### End-to-end measurements

| Call | Peak before → after | 1 worker ms before → after | 4 workers ms before → after |
|---|---:|---:|---:|
| Three sparse `clip` inputs | 9 → 5 MiB | 5.18 → 3.56 | 3.56 → 2.13 |
| Two sparse `clip` inputs and a scalar | 8 → 5 MiB | 4.65 → 3.51 | 2.87 → 1.99 |
| Four sparse `hyp2f1` inputs | 228.1 → 188.1 KiB | 2.74 → 2.59 | 1.42 → 1.43 |
| Broadcast add | 8 → 8 MiB | 4.75 → 4.89 | 3.22 → 3.12 |
| Broadcast multiply | 4 → 4 MiB | 5.30 → 5.14 | 4.77 → 4.54 |

With 64 positions and one worker, three-sparse `clip` took 4.93 µs before
and 4.30 µs after. Treat small timing changes with caution. In a separate
20-sample comparison, `hyp2f1` took 2.57 and 2.60 ms with one worker.
Its 40 KiB memory saving was repeatable. Broadcasts continue to use the
merge. All 12 retained-prefix cases matched in peak and retained bytes.
The stripped timing executable, now including `hyp2f1`, shrank by 4 KiB.

On a second Colab runtime, one-worker Integer addition used 65,536
exceptions per operand at every third position. Each median covers 200
calls across ten alternating runs. Adding the input to itself improved
from 1.25 to 1.07 ms. When just the last position differed, addition
took 1.79 and 1.83 ms. Adding disjoint inputs immediately after the
matching case slowed from 2.65 to 2.87 ms.

### Disjoint inputs

Timing only the disjoint addition reproduced the slowdown on both
runtimes. Medians rose from 2.55 to 2.76 ms and from 4.50 to 4.94 ms.
In a separate control on the latter host, using the previous slot reader
with the new planner took 4.52 ms against 4.47 ms for the baseline.
That control only works for inputs requiring a merge.

A prototype chose between two compile-time versions of the mapper
before entering the block loop. In a 60-call comparison on the same
host, disjoint addition took 4.56 ms on the baseline, 4.99 ms with the
shared mapper and 4.38 ms in the prototype. The prototype also produced
two specialized copies of the block path. Its stripped addition driver
grew from 104,504 to 116,792 bytes. Revision `1f465e3` kept one mapper
and accepted this cost for disjoint inputs.


## Selecting a slot reader per block

The aligned evaluator checks the layout at the start of a block and
passes a specialized reader to the existing executor. A late fill and
its diagnostic replay use this same evaluator. The collector and the
pruning logic stay independent of the row format.

### Reproduce the addition comparison

The [addition driver](add.mojo) defaults to 65,536 Integer exceptions per
input. The first operand stores every third position. The `equal` case adds
the operand to itself. The `independent` case constructs a second operand
with the same positions. The other cases move the last position or all
positions forward by one. Each call checks the output count and two values
outside the timed interval. Run from the project root on idle Linux CPUs.

```bash
out=build/sparse_add
for rev in 7934264 1f465e3; do
    mkdir -p "$out/$rev"
    git archive "$rev" src | tar -xf - -C "$out/$rev"
done
for rev in 7934264 1f465e3 current; do
    source_dir="$out/$rev/src"
    if [ "$rev" = current ]; then source_dir=src; fi
    pixi run --locked mojo build -O3 -j3 --fp-mode=contract=off --Werror \
        -I "$source_dir" experiments/sparse_layouts/add.mojo -o "$out/add-$rev"
    strip -o "$out/stripped-$rev" "$out/add-$rev"
    wc -c "$out/stripped-$rev"
done
CPU=2 CPUS=0-3 python3 experiments/sparse_layouts/add_report.py \
    "$out/add-7934264" "$out/add-1f465e3" "$out/add-current"
```

The [report](add_report.py) rotates executable order in both directions.
Pass `--stored 65535` or `--stored 65537` to check either side of the block
boundary. Build all executables with the same driver. Earlier results
used the three cases that predate `independent`.
With three versions each median includes 120 calls per case, discarding
two warmups per run. The first revision always allocated rows. The second
introduced coordinate sharing and checked the layout at each position.
The current version selects a reader at the start of each block.

### Results on High-RAM Colab Linux x86-64

The builds used locked Mojo 1.3.0. The table gives milliseconds per
addition on the same runtime, with inputs constructed before timing.

| Workers | Positions | Fixed rows (`7934264`) | Per position (`1f465e3`) | Per block |
|---:|---|---:|---:|---:|
| 1 | Equal | 1.894 | 1.684 | 1.388 |
| 1 | Last position differs | 2.646 | 2.745 | 2.560 |
| 1 | Disjoint | 4.237 | 4.446 | 4.046 |
| 4 | Equal | 1.169 | 0.801 | 0.770 |
| 4 | Last position differs | 1.880 | 1.815 | 1.763 |
| 4 | Disjoint | 2.743 | 2.552 | 2.516 |

The stripped addition executable grew from 120,888 to 124,984 bytes.
In the earlier disjoint-only driver the stripped sizes were 104,504
bytes for the per-position version, 112,696 for block dispatch and
116,792 for two versions of the whole block loop. In an 80-call run on
one worker, disjoint addition took 4.65, 4.08 and 3.98 ms respectively.
Specializing the whole loop took more space for a small extra gain.

Use `1f465e3` in the collection commands above to repeat the other
comparisons. The stripped collection driver grew from 2,660,408 to
2,684,984 bytes (0.9%). Peak and retained allocations matched for all
37 collection cases and all 12 retained-prefix cases. Matching positions
still share the input coordinates.

In a second addition run we alternated the order of `1f465e3` and the
block version for 12 pairs. Each trial used two warmups and 20 timed
calls. Taking the median of trial medians, one-worker disjoint addition
fell from 4.455 to 4.048 ms (9.1%). All three one-worker cases improved
in every pair. Four-worker disjoint addition was effectively flat
(2.625 to 2.648 ms, faster in 7 of 12 pairs).

### Effects on other operations

These collection driver medians are in milliseconds. The cases use
131,072 positions except for `hyp2f1`, which uses 1,024.

| Case | 1 worker, per position | 1 worker, per block | 4 workers, per position | 4 workers, per block |
|---|---:|---:|---:|---:|
| Broadcast add | 4.802 | 4.703 | 2.898 | 3.070 |
| Broadcast multiply with pruning | 5.134 | 5.358 | 4.453 | 4.578 |
| Sparse `clip` | 3.395 | 3.760 | 1.856 | 2.159 |
| Mixed `clip` | 3.296 | 3.442 | 1.707 | 1.931 |
| `hyp2f1` | 2.735 | 2.642 | 1.382 | 1.290 |

We repeated the two large `clip` cases in isolation for ten alternating
pairs, with one warmup and 17 timed calls per trial. On four workers the
median of trial medians rose from 2.026 to 2.127 ms for sparse inputs
(5.0%) and from 1.784 to 1.949 ms for mixed inputs (9.3%). The slowdown
also appeared in five of six paired runs of the full collection driver
for each case. One-worker results varied with the workload. In isolation
sparse `clip` went from 3.452 to 3.469 ms and mixed `clip` from 3.108
to 2.982 ms.

## Collecting a fully retained block

### Why the block boundary matters

In a phase timing run at `ec5d85f` on a four-core Intel Xeon, the
131,072-position sparse Integer `clip` case spent 0.37 ms aligning
positions, 0.87 ms evaluating scalars and 1.11 ms collecting the output.
Each phase is a separate median. The timing probes were removed for the
end-to-end comparison.

A 1 MiB block holds 65,536 Integer results, including the representative
fill. With 65,535 exceptions and an early gap, the old collector appended
every surviving value and position individually. One more exception
enabled the existing multi-block transfer. Collection alone dropped from
1.01 ms to 0.49 ms at that boundary.

The collector now checks the first scalar block for surviving exceptions
even when it fits the entire result. If every exception survives, it
removes the fill, transfers the value list and copies the coordinates.
If any exception is pruned, the collector copies the surviving prefix
and skips the first rejected exception when scanning the rest. Longer
retained prefixes also use a bulk copy for the positions. The alignment
planner compares equal-length coordinate buffers in bulk in both the
shared and merged paths.

### Reproduce the comparison

The collection driver accepts `clip` and a stored count after the worker
and sample counts. This runs the two Integer cases without the separate
planning probes or other operations. Each sparse operand stores every
other position. The mixed case uses a scalar lower bound. Both cases
retain all exceptions.

```bash
out=build/clip
mkdir -p "$out/base"
git archive ec5d85f src | tar -xf - -C "$out/base"
bash experiments/sparse_layouts/collect.sh "$out/base/src" "$out/old"
bash experiments/sparse_layouts/collect.sh src "$out/new"
CPU=2 CPUS=0-3 python3 experiments/sparse_layouts/collect_report.py "$out/old" "$out/new" --clip
CPU=2 CPUS=0-3 python3 experiments/sparse_layouts/collect_report.py "$out/old" "$out/new"
```

The isolated report alternates build order over eight paired trials per
size and worker count. Each trial discards two warmups and takes the
median of 20 timed calls. The last column counts trials in which the new
build was faster. Raw samples are in `$out/new/clip_timings`.

### Results on High-RAM Colab with locked Mojo 1.3.0

Each runtime used one physical core per worker on Linux x86-64. The
tables show milliseconds per call with four workers, comparing `ec5d85f`
with the revised collector and alignment check on the same runtime.

On an Intel Xeon at 131,072 entries, sparse bounds improved in seven
of eight pairs and mixed bounds in all eight. With one worker at this
size each case improved in four of eight pairs. The one-worker medians
went from 3.907 to 3.936 ms and 3.325 to 3.385 ms respectively.

| Stored | Sparse before | Sparse after | Mixed before | Mixed after |
|---:|---:|---:|---:|---:|
| 64 | 0.0044 | 0.0024 | 0.0041 | 0.0022 |
| 8,192 | 0.339 | 0.099 | 0.325 | 0.092 |
| 65,535 | 2.642 | 0.877 | 2.501 | 0.787 |
| 65,536 | 1.076 | 1.014 | 0.966 | 0.906 |
| 65,537 | 1.111 | 1.066 | 0.992 | 0.953 |
| 131,072 | 2.315 | 2.160 | 2.023 | 1.922 |
| 196,608 | 4.775 | 4.589 | 4.316 | 4.241 |

In the full collection workload, eight pairs with one warmup and five
timed calls per trial gave 2.235 to 1.970 ms for sparse bounds and
2.010 to 1.818 ms for mixed bounds.

To check the first rejected exception, a separate mixed case used 65,535
stored positions with the same bounds and fill. It kept a prefix of 2s
and replaced the remaining inputs with −2 so they clipped to the fill.
With only the last exception rejected, scanning the prefix twice took
1.884 ms against a 1.416 ms baseline. Resuming after the first rejection
took 1.017 ms against 1.445 ms in a fresh run. All six pairs improved
with the fix. Each trial used two warmups and 14 timed calls. With
32,767 survivors the same comparison went from 1.187 to 0.955 ms.

For comparison, an earlier prototype on an AMD EPYC 7B12 had the
same all-retained optimization. It still scanned the prefix twice on a
partial prune. These isolated cases all retain the entire output.

| Stored | Sparse before | Sparse after | Mixed before | Mixed after |
|---:|---:|---:|---:|---:|
| 8,192 | 0.323 | 0.107 | 0.320 | 0.101 |
| 65,535 | 2.141 | 0.656 | 2.019 | 0.586 |
| 65,536 | 0.715 | 0.665 | 0.637 | 0.605 |
| 65,537 | 0.730 | 0.699 | 0.656 | 0.626 |
| 131,072 | 1.424 | 1.368 | 1.260 | 1.200 |
| 196,608 | 3.461 | 3.383 | 3.232 | 3.122 |

At 131,072 entries the sparse and mixed cases improved in six and
seven of eight pairs respectively. A separate eight-pair run of the
full collection workload gave 1.466 to 1.418 ms for sparse bounds and
1.336 to 1.258 ms for mixed bounds. Each trial in that run used five
timed calls after one warmup.

### Memory and code size

When the block includes the fill, removing it leaves one spare value
slot. For 64 Integer exceptions, peak requested bytes for both `clip`
cases fell from 3,104 to 1,776 and retained bytes rose from 1,752 to
1,768. The 4,096-element Float identity case went from 770,128 to
328,024 peak bytes, retaining 72 extra bytes. The 1,024-element
`hyp2f1` case also retained 72 extra bytes. The 131,072-element `clip`
cases kept the same peak and retained sizes. On Intel, all 12 prefix
cases retained the same number of bytes. Peak usage fell from 2,949,088
to 2,359,264 bytes for 14,561 survivors, and from 4,849,632 to 4,718,544
for 29,124. The other ten peaks were unchanged.

The stripped Intel collection executable stayed at 2,684,984 bytes.
Its text size as reported by GNU `size` grew by 2,064 bytes. The focused
addition driver grew from 124,984 to 129,080 stripped bytes, including
528 more bytes of text. Moving the specialized slot reader out of line
saved 4 KiB in an exploratory Intel `clip` executable but raised
one-worker disjoint addition from 4.32 to 5.56 ms. The selected version
keeps the block reader inline.

### Addition control

The standalone Integer addition driver used 65,536 exceptions per
operand and the same pinned CPUs. In 12 alternating pairs of trials
(two warmups and 20 timed calls each), matching and almost matching
positions regressed. The disjoint single-worker case was effectively
flat. These are medians of trial medians in milliseconds.

| Positions | 1 worker before | 1 worker after | 4 workers before | 4 workers after |
|---|---:|---:|---:|---:|
| Equal | 1.400 | 1.502 | 0.802 | 0.880 |
| Last position differs | 2.754 | 2.816 | 1.947 | 2.095 |
| Disjoint | 4.340 | 4.319 | 2.931 | 3.027 |

### Follow-up at the Integer block boundary

On an Intel Core i9-9980HK running Linux x86-64 and locked Mojo 1.3.0,
the original driver reproduced a smaller one-worker slowdown for
self-addition from `ec5d85f` to `d901610` (828 to 848 µs). In a separate
instrumented build the median alignment time rose from 0.41 to 12.70 µs.
The bulk comparison scanned all 65,536 positions even for `x + x`.
Checking the shared coordinate owner first avoids that scan. Two distinct
owners still need the full equality check.

With one representative fill, 65,536 exceptions require 65,537 evaluations.
The first block can hold the entire result once the fill is removed. The
collector reuses that buffer and appends the final coordinate only if
the last result survives pruning. This also helps independent inputs.

The following comparison uses `d901610` and the revised implementation,
with the four-case driver built against each source tree. Timings are
medians of trial medians in microseconds on CPU 2. Each of 16 pairs
alternated executable order, discarding two warmups and timing 20 calls
per case. No compilation ran during this comparison.

| Positions (65,536 per operand) | Before | After | Faster pairs |
|---|---:|---:|---:|
| Same operand | 825.58 | 780.22 | 15/16 |
| Independent, identical positions | 838.01 | 798.95 | 14/16 |
| Last position differs | 1,440.97 | 1,442.69 | 8/16 |
| Disjoint | 2,222.49 | 2,224.60 | 6/16 |

The original three-case driver also improved one-worker self-addition,
from 862 to 803 µs in 12 pairs, with all 12 faster. Its nearly equal
and disjoint medians rose about 2.4%, with six and seven faster pairs
respectively. Median changes within pairs were +0.6% and −0.4%.

On CPUs 2–5 with four workers, the four-case driver improved self-addition
in 12 of 16 pairs, independent inputs and nearly equal positions in 11
each, and disjoint inputs in seven. Sampled CPU 2 frequencies ranged from
1.4 to 4.5 GHz during these runs. Four-worker timing varied too much to
give a reliable speedup estimate.

The stripped addition and collection drivers stayed at 129,456 and
2,685,360 bytes respectively. GNU `size` reported 548 more bytes of
text for the original three-case addition driver and 1,496 more for
collection.

The first version also sent complete one-block outputs through the prefix
collector. It cut one-worker self-addition time by 14%, but four-worker
`clip` slowed by 6–8% at 65,535 and 65,537 entries. Keeping the direct
copy for complete blocks left a 5.5% gain for self-addition.

The final `clip` run used eight alternating pairs with two warmups and
20 timed calls. At 65,536 entries one-worker sparse and mixed bounds
improved in every pair, from 858 to 819 µs and 809 to 772 µs. Both
four-worker cases improved in seven pairs. At 65,535 and 65,537 entries
the median of the within-pair changes was within 0.6% of baseline for
one worker and 1.8% for four. Pairing matters here. At 65,535 entries
the four-worker baseline alone ranged from 403 to 1,394 µs for sparse
bounds. In the separate six-pair mixed case that prunes only the final
exception, one-worker time fell from 1,978 to 1,950 µs. Four-worker time
rose from 2,199 to 2,247 µs, with only one faster pair.

To measure peak allocation, run `./memory 1 2 clip 65536` in each collection
build directory. Sparse and mixed bounds both fell from 2,621,480 to
1,573,088 peak requested bytes. Retained storage stayed at 1,573,080 bytes.
The peaks at 65,535 and 65,537 entries were unchanged.
