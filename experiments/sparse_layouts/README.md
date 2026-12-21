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
