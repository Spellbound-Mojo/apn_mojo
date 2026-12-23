# Choosing grids for high-precision Gauss integration

**Keep the 192-bit middle grid when adding 256-bit cells.** Both
candidate builds met the same 202 of 230 goals. The third grid saved
time on moderate requests and added less than 1% to each executable.
The new configurations remain opt-in experiments.

## Design

The [generator](table.py) accepts repeated `--wide-bits` flags in
increasing order. Each width has independently certified node and
weight cells for the ten orders from 4 through 40. The generated
selector picks the smallest adequate grid and saturates at the
finest available width. A solve decodes only the grid it uses for
that panel.

The [rule](rule.mojo) starts with the absolute goal plus 16 guard
bits. Before decoding an order, it checks both working precision and
the exponent in the [ellipse bound](ELLIPSE.md). The latter is `4n`
for ρ = 4 or `6n` for ρ = 8. If either exceeds the current width,
the rule promotes directly to the smallest adequate grid. A retry
can promote again. No switch repeats a callback or discards a
certified panel. Existing public defaults are unchanged.

One interaction mattered independently of the grid. On
`2^32 exp(x)` the large midpoint can consume more than the available
guard bits. At 128 requested bits, the monitor used to stop at
108 bits after 215 calls, just before a working-precision retry.
The monitor now defers stopping while relative accuracy is within
16 bits of the working precision, the midpoint exponent exceeds
the spare bits and a higher precision is available. The tree still
decides when to retry. The same request reached 151 bits in 368
calls. The 200-bit request with 256-bit cells reached 201 bits
in 1,598 calls.

## Accuracy at equal budgets

The [accuracy sweep](grids.csv) uses 115 integrand and goal
combinations with both Simpson and range fallbacks. All three
builds enable expansion, retention and plateau monitoring. Each
solve has 4,095 calls. Goals concentrate on precision boundaries,
so completion rates describe this workload.

| Workload | Requests | 128/192 met | 128/256 met | 128/192/256 met |
|---|---:|---:|---:|---:|
| exp | 54 | 34 | 52 | 52 |
| 2³² exp | 68 | 28 | 54 | 54 |
| Nearby pole | 56 | 30 | 46 | 46 |
| Nearby branch cut | 52 | 32 | 50 | 50 |
| Total | 230 | 124 | 202 | 202 |

Both 256-bit builds preserved every prior success and gained 78.
Each took 165,227 calls across the sweep, down from 308,455.
They matched on stop reason, calls and working precision for all
230 requests. Only the branch cut at a 176-bit goal differed in
whole-bit accuracy. With either fallback the 128/256 build delivered
186 bits and the three-grid build delivered 185.

At a 192-bit goal with the range fallback, the finer grid recovered
all four requests. The table reports achieved bits and calls.

| Workload | 128/192 | Either build with 256 |
|---|---:|---:|
| exp | 188 / 571 | 203 / 38 |
| 2³² exp | 155 / 295 | 199 / 252 |
| Nearby pole | 180 / 4,095 | 195 / 1,009 |
| Nearby branch cut | 189 / 4,095 | 204 / 1,005 |

A separate replay of 1,250 distinct requests in the [ellipse study](ellipse.csv)
reproduced the earlier 128/192 stop reasons, bit counts and calls.
Both new builds gained 52 goals and lost none on that set.

## Runtime and promotions

The [first run](grid_times.csv) and [repeat](grid_times_repeat.csv)
used the range fallback and the same 4,095-call limit as the accuracy
sweep. In the ten cases that finished on the 192-bit middle grid,
the three-grid build reduced median time by 25.3% and 26.8% compared
with 128/256. Across all 23 cases the corresponding reductions were
19.6% and 20.2%. Each figure is the median of the per-case reductions.

These are first-run medians in milliseconds per solve. At a 192-bit
goal the 128/192 build returned less accuracy than requested.

| Workload | Goal | 128/192 | 128/256 | 128/192/256 |
|---|---:|---:|---:|---:|
| exp | 80 | 0.287 | 0.285 | 0.289 |
| exp | 128 | 0.673 | 0.913 | 0.677 |
| exp | 155 | 0.524 | 0.695 | 0.524 |
| exp | 176 | 0.598 | 0.801 | 0.595 |
| exp | 177 | 0.594 | 0.827 | 0.812 |
| exp | 192 | 9.998 | 0.906 | 0.923 |
| 2³² exp | 96 | 4.084 | 5.383 | 4.272 |
| 2³² exp | 128 | 6.431 | 8.637 | 6.664 |
| Nearby pole | 152 | 16.152 | 20.817 | 15.661 |
| Nearby branch cut | 155 | 7.471 | 10.055 | 7.536 |

The three-grid build promoted once in 36 solves and twice in four.
The two-step cases were scaled exp at 96 and 112 bits with each
fallback. They started at 128, selected 192 for the order and then
used 256 when the solver raised working precision.

For 12 cases ending at the finest width after promotion, we also ran
the same binary starting on its finest grid. All controls matched
on achieved bits, calls, working precision and stop reason. Across
these controls, delaying the switch reduced median time by 19.7%
and 20.5%. This measures the net effect of using cheaper cells
before a switch, including the switching cost. For the four three-grid
controls, time fell by 18.3–23.2% across both runs.

The guard-bit cutoff has a cost. For exp, going from 176 to 177
requested bits switched the starting grid from 192 to 256. Both
requests reached 183 bits in 34 calls. The older build still met
177 bits with 192-bit cells. This is a useful test case for delaying
promotion near the boundary.

Both runs used Mojo 1.3.0 (421b1046) on Linux x86-64 with an Intel
Core i9-9980HK. The harness pinned fresh workers to logical CPU 4
for 21 shuffled rounds per run. All 3,402 timing witnesses passed
independent rational checks. Median relative interquartile ranges
were 7.6% and 9.5%. Small timing differences are inconclusive.

## Binary size

The [size measurements](grid_sizes.csv) include the generated Mojo
source, both optimized Linux executables and their ELF sections.
These are whole experiment workers. No generated table is linked
into the public package.

| Grids in bits | Generated source bytes | Timing worker bytes | Accuracy worker bytes |
|---|---:|---:|---:|
| 128/192 | 32,862 | 3,185,368 | 2,972,936 |
| 128/256 | 37,115 | 3,185,368 | 2,977,032 |
| 128/192/256 | 55,478 | 3,215,528 | 2,999,000 |

Adding the 192-bit middle grid to 128/256 grew the timing worker
by 30,160 bytes (0.95%) and the accuracy worker by 21,968 bytes
(0.74%). Generated source grew by 18,363 bytes.

## Reproduction

From the repository root on Linux, choose an available logical CPU.

```sh
bash experiments/certified_calculus/gauss/run.sh 4 grids
PYTHONPATH=experiments/certified_calculus python3 experiments/certified_calculus/gauss/grids.py \
    build/gauss --cpu 4 --output build/gauss/grid_repeat
```

The [runner](run.sh) generates all three configurations and runs
the [panel tests](panel_checks.mojo) optimized and under
AddressSanitizer. The [study](grids.py) writes `grids.csv`,
`grid_sizes.csv`, `grids/results.csv` and `grids/samples.csv` under
`build/gauss/`. In these files `pair` means 128/192, `wide` means
128/256 and `triple` means 128/192/256. A `_finest` suffix selects
the control starting at the finest width.

All 31 panel checks passed in each optimized and sanitized build.
The original single-grid build also passed the optimized suite.
The generator rejected duplicate and descending grid widths.
