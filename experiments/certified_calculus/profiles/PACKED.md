# Packed samples for certified integration

The [solver](../../../src/apn_mojo/calculus/integration.mojo) keeps the
adaptive panel tree and stores Simpson samples in pages of 64 logical
positions. At an 80-bit goal the three benchmark integrals used **41–43%
less peak heap storage** than the dictionary at `e05d3ff`. All 55
[allocation profiles](packed.csv) agreed with the dictionary worker on
exact bounds, callback count, working precision and stopping reason.

## Addressing and ownership

The two original endpoints have slots 0 and 1. Panel `i` introduces an
exact midpoint at slot `i + 2`. Adjacent panels can therefore share
points even when a parent fell back to the range rule. A left child
inherits its left endpoint and a right child inherits its right endpoint.
Walk up the parent links until the other side of a split identifies the
midpoint, or until the original endpoint is reached. This walk can
take time proportional to tree depth. It adds no fields to a panel.

A 64-bit word records which samples exist on a page. The population
count of the bits below a slot gives its position in a packed list.
Inserting a previously skipped endpoint moves at most 63 other values.
A nonfinite sample still sets its bit, so a failed enclosure costs one
evaluation at that precision. A precision retry creates fresh pages.
The range rule uses no point cache.

## Why pack partial pages

The [initial trial](README.md) grew a list of optional balls up to
the highest occupied slot in each page. It used no cache when every
derivative failed. Scattered successes could still allocate thousands
of unused positions.

These controls integrate exp(x) on [0, 1] at a 40-bit goal with 65,535
calls. The derivative callback succeeds only when the exact dyadic
midpoint numerator is divisible by 17 (`few`) or 257 (`rare`). The table
shows retained **cache bytes**. The tree has the same size within
each row.

| Control | Points | Dictionary | 256 optional slots | 32 optional slots | Packed |
|---|---:|---:|---:|---:|---:|
| few | 6,949 | 1,216,528 | 3,422,208 | 3,441,920 | 1,057,632 |
| rare | 390 | 76,048 | 2,769,248 | 777,104 | 59,440 |

## End-to-end comparison

The table gives **peak requested MiB** across the tree, sample cache
and temporaries, followed by median milliseconds per solve. An
[uninstrumented comparison](packed_timing.csv) alternated the two
workers over eight rounds on Linux x86-64, CPU 4, Mojo 1.3.0.
All 128 pairs returned identical certificates. The [original study](README.md)
describes the allocation counter and timing method.

| Simpson, goal 80 bits | Bits attained | Calls | Dictionary MiB | Packed MiB | Dictionary ms | Packed ms |
|---|---:|---:|---:|---:|---:|---:|
| exp(x) | 80 | 61,648 | 24.77 | 14.03 | 221.54 | 210.56 |
| x⁵ | 75 | 65,535 | 24.77 | 14.52 | 156.17 | 144.61 |
| 16 exp(−16x) | 66 | 65,535 | 24.77 | 14.52 | 258.69 | 256.28 |

The last two integrals still reached the call limit. The smaller cache
does not change convergence. The median process peak for exp(x) fell
from 45.10 to 32.01 MiB. Process memory includes runtime and allocator
costs. Treat small timing differences cautiously.

## Stress verification

The [trace driver](../stress.mojo) compares both builds on 778 solves.
It records each callback's role, precision and exact argument bounds,
then the termination state, evaluation count and final integral or gap.
The 182,657 callback records and all result records matched byte for
byte. The driver checks every finite result against an exact integral.

Cases include paths down the left and right edges and around 1/3,
reaching depth 305. Other cases mix Simpson and range panels, cache
nonfinite values, use non-dyadic endpoints, interrupt splits and
retry an 8-bit start with 24- and 64-bit caps. The [unit tests](../../../tests/test_integration.mojo)
also fill a page backwards with multiword values and interrupt solves
at page boundaries.

## Reproduce

From the repository root on Linux x86-64, use an available logical
CPU for timings. Both workers below use the same driver.

```bash
set -eu
mkdir -p build
here=experiments/certified_calculus
out=$(mktemp -d "$PWD/build/packed-check.XXXXXXXX")
git archive e05d3ff src | tar -xf - -C "$out"
for version in dictionary packed; do
    source=src
    if [ "$version" = dictionary ]; then source="$out/src"; fi
    for program in stress measure; do
        pixi run --locked mojo build -O3 -j3 --Werror --fp-mode=contract=off \
            -I "$source" -I "$here" "$here/$program.mojo" -o "$out/$version-$program"
    done
    "$out/$version-stress" > "$out/$version.trace"
done
cmp "$out/dictionary.trace" "$out/packed.trace"
bash "$here/storage.sh" "$out"
python3 "$here/storage.py" --probe "$out/probe" --worker "$out/dictionary-measure" \
    --output "$out/packed.csv"
python3 "$here/storage_time.py" "$out/dictionary-measure" "$out/packed-measure" \
    --cpu 4 --output "$out/timing"
```
