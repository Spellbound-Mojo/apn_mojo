# Storage in adaptive integration

**The solver now uses [packed sample pages](PACKED.md).** This page
records the original dictionary baseline and the two exploratory patches
at revision `e05d3ff`. For the 80-bit
integral of `exp(x)` on `[0, 1]`, the cache held 11.63 MiB of the solver's
20.23 MiB of live heap allocations. Paging cut the cache to 5.65 MiB
and removed most temporary storage during growth. The final implementation
also packs partially populated pages.

## Where memory goes

Each row measures the original dictionary solver on `[0, 1]`. The tree and
cache columns count live bytes at the end of refinement. Peak covers
the whole refinement, including old and new buffers during growth.
All sizes are MiB of requested heap storage.

| Integrand | Rule | Goal | Bits attained | Calls | Tree | Cache | Live | Peak |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| exp(x) | Range | 40 | 15 | 65,535 | 12.50 | 0 | 12.50 | 18.75 |
| exp(x) | Simpson | 64 | 64 | 7,096 | 1.05 | 0.85 | 1.90 | 2.06 |
| exp(x) | Simpson | 80 | 80 | 61,648 | 8.60 | 11.63 | 20.23 | 24.77 |
| x⁵ | Simpson | 80 | 75 | 65,535 | 8.75 | 11.78 | 20.53 | 24.77 |
| 16 exp(−16x) | Simpson | 80 | 66 | 65,535 | 8.75 | 11.78 | 20.53 | 24.77 |

A full tree of 15,412 leaves has 30,823 nodes. In the exponential
80-bit case the node list reserved 32,768 slots of 200 bytes each,
or 6.25 MiB. Numeric allocations brought the tree to 8.60 MiB. The
30,825 cached points account for 57.5% of live bytes. The balance
depends on capacity. For the same integral at 64 bits, the tree was
the larger owner.

The capacity sweep holds precision at 96 bits and changes the number
of leaves for x⁵. Moving from 8,192 to 8,193 leaves doubled the node
buffer from 3.125 to 6.25 MiB. Peak requested storage for Simpson rose
from 12.38 to 16.52 MiB. This jump is visible even though those two
runs differ by only four callback calls.

## Alternatives at equal work

The [dictionary](dictionary.csv) uses rational coordinates as keys.
The [indexed trial](indexed.patch) gives each panel a midpoint slot
and two endpoint indices. This saved memory on smooth functions
but allocated 8 MiB for unused slots when every derivative enclosure
failed and the solver used the range rule throughout.

The [paged trial](paged.patch) reserves logical indices 0 and 1 for
the original endpoints and index `i + 2` for panel `i`'s midpoint.
To locate an endpoint it follows parent links to the split that first
created that point. It grows pages of up to 256 optional values as
points are evaluated. A missing value remains distinct from a cached
nonfinite sample. Range-only runs and the failed-derivative case
allocate no point storage.

| Case | Dictionary peak MiB | Indexed peak MiB | Paged peak MiB | Paged reduction |
|---|---:|---:|---:|---:|
| exp(x), 80 bits | 24.77 | 15.88 | 14.25 | 42.5% |
| x⁵, 80 bits | 24.77 | 15.88 | 14.75 | 40.4% |
| 16 exp(−16x), 80 bits | 24.77 | 15.88 | 14.75 | 40.4% |
| exp(x), derivative always unavailable, 40 bits | 18.75 | 26.75 | 18.75 | 0% |

All 53 configurations matched the original exact endpoints, stop reason,
achieved bits, working precision and callback count. The [paged results](paged.csv)
show lower peaks in 32 cases and equal peaks in 21. The [indexed results](indexed.csv)
show one regression. None of the layouts changed which 25 configurations
met the goal. The others were limited by the call budget, including the
22 deliberate stops in the capacity sweep.

### Timing and process memory

The [timing comparison](paged_timing.csv) uses uninstrumented binaries.
These are medians for the 80-bit Simpson cases.

| Integrand | Dictionary ms | Paged ms | Dictionary peak RSS MiB | Paged peak RSS MiB |
|---|---:|---:|---:|---:|
| exp(x) | 216.84 | 208.26 | 44.93 | 31.69 |
| x⁵ | 153.60 | 141.68 | 45.13 | 32.12 |
| 16 exp(−16x) | 257.12 | 247.21 | 45.11 | 32.46 |

The [timing runner](../storage_time.py) alternated which binary ran first
over eight shuffled rounds on logical CPU 4. Each of the 112 pairs had
identical certificates. Each process reported its Linux high-water RSS
after warm-up and one target solve. Timing excludes startup and output.
Process RSS includes the runtime, allocator and resident pages. The
allocation probe counts requested bytes and can give a different peak.

## How the attribution works

The [probe](../storage.mojo) runs the public solver and replays its
`_area` and `_split` operations up to the observed callback count.
It checks both exact endpoints. This measurement covers complete
enclosures at a single working precision. It rejects precision retries
and unresolved covers. Each replay starts with fresh containers.

The [counter](../../sparse_layouts/collect.cpp) tracks the executable's
Mojo aligned allocator and direct `malloc` calls for integer magnitudes.
It excludes prebuilt inputs, the tracking table, stack storage, allocator
overhead and allocations internal to shared libraries. A replay records
live bytes, drops the tree, records the remaining bytes and drops the
cache. A second replay reverses the order. The bytes released by each
owner when dropped first are exclusive to that owner. The balance is
shared. All runs returned to zero and reported zero shared bytes between
the two owners.

The [driver](../storage.py) also compares every witness with the ordinary
worker and checks the exact bounds against independent rational references.
The suite includes 30 accuracy cases, one failed-derivative control and
22 matched-size runs.

## Reproduce

Run from the repository root on Linux x86-64 with Mojo 1.3.0. The
measurements used compiler build 421b1046 on an Intel Core i9-9980HK.
The linker wrappers depend on this runtime's allocator symbols.
Choose an available logical CPU for the paired timings.

```bash
set -eu
mkdir -p build
study=$(mktemp -d "$PWD/build/cache-study.XXXXXXXX")
git archive e05d3ff src experiments | tar -xf - -C "$study"
cd "$study"
here=experiments/certified_calculus
build_worker() {
    mkdir -p build
    pixi run --locked mojo build -j4 -O3 --Werror --fp-mode=contract=off \
        -I src -I "$here" "$here/measure.mojo" -o build/measure
    bash "$here/storage.sh"
}
build_worker
python3 "$here/storage.py"
trial=$(mktemp -d "$PWD/build/storage-trial.XXXXXXXX")
cp -R src experiments "$trial/"
patch -d "$trial" -p1 < "$here/profiles/paged.patch"
(cd "$trial" && build_worker)
python3 "$here/storage.py" --probe "$trial/build/storage/probe" \
    --output "$trial/build/storage/results.csv"
python3 "$here/storage_time.py" build/measure "$trial/build/measure" --cpu 4
```

The baseline report is in `build/storage/results.csv`. Paired raw samples
and medians go to `build/storage/comparison/`. To repeat the first trial,
start a fresh copy and apply `indexed.patch` instead. Each patch changes
only the integration module and the probe that inspects its cache.

## Follow-up

The paged trial passed all 13 integration tests in optimized and
AddressSanitizer builds. Endpoint lookup can walk the depth of an
unbalanced tree. The [follow-up study](PACKED.md) checks one-sided
refinement, partial derivative coverage, precision changes and
interruptions during a split.
