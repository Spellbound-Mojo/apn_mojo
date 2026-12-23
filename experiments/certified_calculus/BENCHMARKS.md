# Certified calculus at matched accuracy

**Use bisection by default.** Try `bracket_root[f, derivative]` with
`newton=True` for high accuracy when the derivative is cheap to enclose.
The [worker](measure.mojo) now uses the public API for every case.
The [runner](measure.py) verifies the answers independently.

## Public solver after refinement

The [updated measurements](refinement.csv) include sign checks, early
proof of uniqueness on the original interval and the option to fall
back to bisection. Each row compares the two public methods at the same
width goal. Times are median microseconds per solve. The ratio divides
bisection time by Newton time.

| Root | Bits | Bisection µs | Calls | Newton µs | Calls | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| √2 | 32 | 13.81 | 36 | 16.72 | 12 | 0.83× |
| | 80 | 59.71 | 84 | 62.45 | 15 | 0.96× |
| | 128 | 142.06 | 132 | 72.78 | 15 | 1.95× |
| | 512 | 1,291.69 | 516 | 269.38 | 19 | 4.79× |
| ln 2 | 32 | 23.79 | 36 | 27.44 | 13 | 0.87× |
| | 80 | 80.98 | 84 | 63.17 | 15 | 1.28× |
| | 128 | 183.85 | 132 | 120.35 | 17 | 1.53× |
| | 512 | 1,826.00 | 516 | 469.19 | 21 | 3.89× |
| 1/3 | 80 | 123.43 | 165 | 9.14 | 7 | 13.51× |

The same machine ran the previous binary immediately before the new
one. For `3x − 1` on `[0, 2/3]` at 80 bits, bisection fell from
330.60 µs to 123.43 µs (**2.68×**). Reusing the inconclusive midpoint
after symmetric cuts reduced the working precision from 4,192 to 96
bits and the call count from 250 to 165, including the uniqueness check.
The fixed-precision control now takes the same 165 calls.

Both runs verified 648 witnesses across 72 cases. All root goals were
met. The same five integration cases reached their call limit in both
runs. The median relative interquartile range was 2.5% before the
change and 3.0% after it.

## Original root experiment

The remaining tables report the [original measurements](results.csv).
That worker included a separate prototype restricted to increasing
functions. The public implementation has since replaced it.

At 128 bits the Newton trial was **2.16× faster for √2** and
**1.73× faster for ln 2**. Both methods proved a unique root on the
input and returned a bracket at most `2⁻ᵇ` wide. The table gives median
microseconds per solve and total callback calls, including the proof
checks. The last column divides bisection time by Newton time.

| Equation and interval | Bits | Bisection µs | Calls | Newton µs | Calls | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| x² − 2 on [1, 2] | 32 | 14.17 | 36 | 17.30 | 15 | 0.82× |
| | 64 | 36.12 | 68 | 34.78 | 15 | 1.04× |
| | 80 | 58.05 | 84 | 57.24 | 17 | 1.01× |
| | 128 | 142.71 | 132 | 66.08 | 17 | 2.16× |
| | 256 | 423.61 | 260 | 128.00 | 19 | 3.31× |
| | 512 | 1,258.75 | 516 | 216.78 | 21 | 5.81× |
| exp(x) − 2 on [0, 1] | 32 | 24.05 | 36 | 26.00 | 15 | 0.93× |
| | 64 | 55.52 | 68 | 59.07 | 17 | 0.94× |
| | 80 | 81.52 | 84 | 55.28 | 17 | 1.47× |
| | 128 | 182.20 | 132 | 105.14 | 19 | 1.73× |
| | 256 | 552.08 | 260 | 202.19 | 21 | 2.73× |
| | 512 | 1,803.84 | 516 | 420.51 | 23 | 4.29× |

At 32 bits, bisection won on both equations despite more calls. At
64 and 80 bits the outcome depended on the function. The consistent
wins from 128 bits make that a useful starting point for testing a
dispatch policy. These cases have cheap derivatives. An expensive
derivative could move the crossover.

Across the root cases, median process peaks were 11.8–12.2 MiB and the
median increases over warm-up were 20–40 KiB. These small differences
are near the measurement floor.

### An exact midpoint that stays uncertain

For `3x − 1` on `[0, 2/3]`, every symmetric split puts the root exactly
at `1/3`. A finite binary midpoint cannot represent that number. The
function enclosure still straddles zero when precision doubles, while
the quarter points have decisive signs.

| 80-bit goal | Maximum requested bits | Calls | Median µs |
|---|---:|---:|---:|
| Public bisection, default precision | 4,192 | 250 | 324.56 |
| Public bisection, precision capped at the starting value | 96 | 244 | 153.77 |
| Experimental Newton | 96 | 9 | 14.58 |

Only six calls separate the two original bisection runs. Carrying
thousands of extra bits through subsequent calls more than doubled
the time. The fixed cap is a diagnostic control. Ordinary roots may
need retries, so the public solver can still raise precision when
quarter points stop contracting the bracket.

### What the Newton trial proves

The trial calls `bracket_root` to establish the initial sign change.
For an interval `X` and its exact midpoint `m`, it checks that the
derivative enclosure is strictly positive and intersects `X` with
`m − f(m)/f′(X)`. The mean value theorem places any enclosed root in
that intersection. The first derivative check also proves uniqueness
on the original input. See the [interval Newton construction](https://academicweb.nd.edu/~markst/cas96.pdf#page=8).

Once the width is within half the target, the trial adds a quarter of
the target width at either end, clipped to the original interval. This
leaves room for decisive signs. The public solver certifies the padded
bracket and checks the derivative again. All those calls count.

The experiment accepted only these increasing functions and failed on a
noncontracting step. The public implementation reuses
[`_Work`](../../src/apn_mojo/calculus/_evaluation.mojo) and the
[existing bracket](../../src/apn_mojo/calculus/roots.mojo), supports
either strict derivative sign and falls back on inconclusive evidence.
It retains the original uniqueness proof throughout refinement.

## Integration

All integrals use `[0, 1]`. The goal is an absolute radius at most
`2⁻ᵇ` around the integral. Each row below compares the cost of meeting
the **same 12-bit goal**. Simpson uses a supplied fourth derivative and
can exceed the goal in a single refinement. Its call counts include
the derivative evaluations.

| Function | Rule | Bits attained | Calls | Median µs | Peak MiB |
|---|---|---:|---:|---:|---:|
| exp(x) | Range | 12 | 7,175 | 21,336 | 15.23 |
| | Simpson | 16 | 8 | 13.40 | 12.21 |
| x⁵ | Range | 12 | 2,399 | 3,724 | 13.15 |
| | Simpson | 15 | 16 | 18.07 | 11.81 |
| 16 exp(−16x) | Range | 12 | 17,023 | 60,032 | 22.10 |
| | Simpson | 12 | 36 | 85.88 | 12.27 |

With a 40-bit goal, the range rule spent all 65,535 calls and reached
15, 16 and 13 bits respectively. Each returned a valid bound. The
following table separates successful Simpson results from budget stops.

| Function | Goal | Bits attained | Calls | Median ms | Peak MiB | Growth MiB |
|---|---:|---:|---:|---:|---:|---:|
| exp(x) | 40 | 40 | 244 | 0.56 | 12.43 | 0.23 |
| | 64 | 64 | 7,096 | 22.56 | 15.69 | 3.48 |
| | 80 | 80 | 61,648 | 219.98 | 45.00 | 32.77 |
| x⁵ | 40 | 40 | 508 | 0.74 | 12.23 | 0.38 |
| | 64 | 64 | 15,856 | 35.08 | 21.46 | 9.58 |
| | 80 | **75, capped** | 65,535 | 157.27 | 45.07 | 33.28 |
| 16 exp(−16x) | 40 | 40 | 1,592 | 4.50 | 13.01 | 0.79 |
| | 64 | 64 | 44,856 | 175.95 | 33.63 | 21.40 |
| | 80 | **66, capped** | 65,535 | 263.52 | 45.46 | 33.27 |

At 80 bits, the successful exponential solve retained 15,412 leaf panels.
The [current tree](../../src/apn_mojo/calculus/integration.mojo) also
keeps internal nodes and a table of point values. The
[storage measurements](profiles/README.md) separate their costs. The
[packed cache comparison](profiles/PACKED.md) covers the final layout
and two cases where few panels have a usable derivative.
The follow-up [Gauss–Legendre experiment](gauss/README.md) uses a
separate callback to certify analyticity and a magnitude bound over
a complex rectangle. It compares the higher-order rule against
Simpson with the packed cache. The [adaptive comparison](gauss/PANELS.md)
then tries smaller boxes near a pole and a branch cut and measures
how much time the solver spends on inconclusive certification.
The [fallback comparison](gauss/FALLBACK.md) removes the need for
a fourth derivative and tests how table size affects accuracy.

## Reproduction and limits

Run the public solver comparison on Linux from the repository root.
Change `--cpu` to an available
logical CPU if necessary.

```sh
mkdir -p build
pixi run --locked mojo build -j4 -O3 --Werror --fp-mode=contract=off \
    -I src -I experiments/certified_calculus \
    experiments/certified_calculus/measure.mojo -o build/measure
python3 experiments/certified_calculus/measure.py --cpu 4
```

- Linux x86-64, Intel Core i9-9980HK, logical CPU 4, Mojo 1.3.0
  (421b1046), Python 3.14.10. One worker ran at a time on the same CPU.
  The host used its normal frequency scaling.
- The runner warmed the core, shuffled cases in nine rounds with a fixed
  seed and started a fresh worker per case and round. Each worker ran a
  four-bit warm-up and one solve at the requested accuracy to estimate
  repetitions for a nominal 20 ms sample. Expensive samples used one
  solve. The timer covers the subsequent loop, including solver setup
  and result disposal. It excludes process startup, reference checks and
  output formatting.
- The runner checked 648 exact witnesses. It verified each root width
  or integral radius and compared it with the reported stop reason.
  It checked √2 by squaring, ln 2 with a bounded series for
  `2 atanh(1/3)`, the exponentials with a bounded factorial series,
  and the remaining answers against exact fractions. All nine
  witnesses per case agreed. Of 72 configurations, 67 reached the goal
  and five exhausted the call budget.
- Peak is the median Linux process high-water RSS from `VmHWM` after
  one target solve. Growth is the median per-process increase from
  immediately after warm-up. These include runtime and allocator effects.
  They cannot isolate allocations in one data structure.
- In the original experiment, the median ratio of the interquartile range to the
  median time was 2.9%. A first sweep covered 58 of the same cases. The median
  absolute change between the two sweeps' medians was 1.5% and the
  largest was 6.3%. Treat small differences cautiously.
- The runner writes per-round samples and a summary to `build/calculus/`.
  In the CSV, `log2` names the equation whose root is the natural logarithm
  of two, `fixed` is the bisection control and `calls` in the stop column
  indicates budget exhaustion.
