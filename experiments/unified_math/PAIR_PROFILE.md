# Sparse pair storage and collection

[The mixed benchmark](README.md#results-for-the-scalar-catalog-and-pairs)
found a 2.54% slowdown at 64 stored entries when changing both package
and call pattern. This profile compares both ways to compute sine and
cosine in one staged Option B executable. It also tries two collector
changes confined to the benchmark.

## Decision

Keep Option B's shared executor, tuple buffer and two-pass collector.
The 64-entry slowdown already appears in the scalar loop. Tuple
packing has a measurable cost, but switching to one collection pass
slowed collection on every nonconstant workload. The
[scalar follow-up](CALL_PROFILE.md) isolates the call order and
benchmarks sharing the numerical work inside the scalar operation.

## Results on 2026-12-20

Stable Mojo 1.3.0 (421b1046), Linux x86-64, AMD EPYC 7B12, High-RAM
Colab, `-O3`, floating-point contraction disabled. Three runs of one
binary yielded 240 matched observations per workload, 60 on each of
four physical cores. An earlier run overlapped other builds and was
excluded. The retained runs had no concurrent Mojo processes detected
by one-second polling. Process CPU time was 96.8–98.2% of wall time
per core and run. The profiler and all 18 tests in the staged and
original sparse suites also passed under AddressSanitizer.

### Where the 64-entry case spends time

Each row compares two scalar streams with the pair variant of the
same workload. Times are medians in nanoseconds. Deltas and ratios
are medians of matched differences and ratios, so they can differ
from calculations on the two time columns. Positive means slower.
The middle 50% shows variation across observations.

| Timer | Separate ns | Pair ns | Delta ns | Change | Middle 50% |
|---|---:|---:|---:|---:|---:|
| Scalar | 108,029.6 | 109,562.5 | +1,548.5 | +1.45% | −0.67 to +3.33% |
| Pack | 576.2 | 795.4 | +220.0 | +38.74% | +29.11 to +48.77% |
| Map | 109,459.2 | 111,786.0 | +1,740.0 | +1.59% | −0.76 to +3.45% |
| Collect | 6,482.5 | 6,482.9 | +13.6 | +0.21% | −1.42 to +2.18% |
| Full | 116,544.4 | 117,853.8 | +1,193.7 | +1.04% | −0.59 to +2.81% |

All four cores showed a small full-call penalty, from 0.60% to 1.49%.
Its magnitude differs from the earlier 2.54% across separate programs.
The scalar control also showed a penalty on all four cores, from
1.17% to 1.64%, without any sparse storage. It changes both evaluation
order and the scalar entry point. These results leave the exact cause
open. The [next profile](CALL_PROFILE.md) holds the order and
destination fixed while changing the scalar expression.

### Collection alternatives and scaling

The first column of changes compares full `sin_cos(x)` with two calls.
The next compares the current collector reading tuples with the same
collector reading two scalar buffers. The remaining columns compare
benchmark-only variants with the current paired path. The reserved
variant also uses one pass.

| Stored entries | Full pair | Collect from tuples | One pass, collect | One pass, full | Reserved, full |
|---|---:|---:|---:|---:|---:|
| 0 | −12.99% | +0.61% | −3.14% | −0.30% | +3.28% |
| 2 | −3.52% | +0.16% | +2.61% | +0.45% | −2.25% |
| 64 | +1.04% | +0.21% | +6.51% | +0.93% | +0.06% |
| 1,024 | +1.14% | −0.03% | +10.45% | +0.56% | +1.32% |
| 4,096 | +1.72% | −0.35% | +7.74% | +0.35% | +0.29% |
| 64, half pruned in cosine | +0.73% | +0.55% | +6.75% | +0.55% | +0.05% |
| 4,096, all pruned in cosine | −0.08% | +3.28% | +12.01% | +7.01% | +8.33% |

A Float occupies 72 bytes and a pair occupies 144. The 65 compact
slots use 9,360 bytes of element storage, the same as two scalar
buffers live together. Separate public calls only need one temporary
scalar buffer at a time. The extra space for a pair can therefore
matter even without tuple padding.

At two entries, reserving capacity helped. At 64 it saved 102 ns
during collection and gave no clear full-call improvement. With
4,096 signed zeros, it doubled retained output capacity from 320 to
640 KiB. That counts index and value list capacities only, excluding
headers, scalar backing allocations and allocator overhead. These
measurements cover one worker and binary64 inputs on this host.
Other numeric families, threaded throughput and macOS ARM64 remain open.

## Reproduce on High-RAM Linux Colab

This report used commit `7c95495`. The same commands also run the
expanded profiler. Keep logs from different binaries and hosts separate.

```sh
pixi run --locked bash experiments/unified_math/profile_pairs.sh --asan
pixi run --locked bash experiments/unified_math/profile_pairs.sh | tee build/pairs-first.log
for repeat in 2 3; do
    pixi run --locked python3 experiments/unified_math/profile_pairs.py build/pairs/profile \
        | tee "build/pairs-$repeat.log"
done
pixi run --locked python3 experiments/unified_math/profile_pairs.py --combine \
    build/pairs-first.log build/pairs-2.log build/pairs-3.log
```

Use the same idle VM for each run and keep the CPU affinity set unchanged.
The [Mojo driver](profile_pairs.mojo) uses one APN worker. The
[runner](profile_pairs.py) pins each process to one logical CPU per
physical core. It discards one forward and reverse sweep and keeps ten
more of each per core. Each process exercises every variant, reversing
the timing order on alternate runs. The summary gives nanoseconds per
call, paired differences, percentage quartiles and per-core medians.
The final `RAW` line holds every retained measurement.

All timed inputs are binary64 with a positive-zero fill, shape
`[1_000_000, 1_000_000]` and flat indices `17 * i`. Each map evaluates
one extra slot for the first gap. The ordinary entries are 0.3125, with
1 as the second entry of the two-entry case. In the pruning cases,
negative zero replaces every other entry at 64 and every entry at
4,096. Its sine preserves the sign and its cosine equals the fill.

The driver checks both outputs against separate `sin` and `cos`
calls before timing. It compares shape, first gap, indices, fill
presence, and the representation of each fill and stored value. Extra
checks cover empty, rank-zero, fully stored and nonzero-fill inputs.

## What each timer includes

| Timer | Reference | Candidate |
|---|---|---|
| Scalar | Two loops over the compact input in work order | One loop calling `float.sin_cos` |
| Pack | Append precomputed results to two exact-capacity `_Values[Float]` buffers | Append the same inputs to one `_Values[Tuple[Float, Float]]` |
| Map | Two calls to the existing sparse `_map`, both results live | One `_map` returning pairs |
| Collect | Build both outputs from precomputed scalar buffers | Use the staged two-pass `_collect_pair` on precomputed pairs |
| Full | `(sin(x), cos(x))` | `sin_cos(x)` |

The timers include release of the objects created in each loop. Pack
copies existing values, while the executor can move fresh results.
Map includes the arithmetic. Full releases the first map's temporary
buffer before the second map runs. These measurements overlap and
cannot be added or subtracted to reconstruct a full call.

The one-pass control visits each compact slot once, calling the same
checked `_Entries.append` for each output. A second control reserves
the input count for both sets of output indices and values before the
same loop. Both use the existing executor unchanged. Neither control
appears in the staged package.
