# Choosing Gauss table precision during integration

**Keep both grids in the experimental solver.** With orders through
40, the combined build came within 2.8% of the fixed 128-bit grid at
80-bit goals. It met all four 128-bit timing goals, including the
square-root endpoint, and every goal reached by either fixed grid
in a separate precision sweep. The public integrator is unchanged.

## How the grid is selected

The [generator](table.py) certifies two sets of node and weight
enclosures independently. Each set contains orders 4 through 40 in
steps of four. The [rule](rule.mojo) decodes only the chosen set.

1. Start with 128 fractional bits for absolute goals through 112 bits.
   This reserves the solver's usual 16 guard bits. Start with 192
   fractional bits for larger goals.
2. Select an order using the existing [truncation bound](README.md#why-the-enclosure-is-valid).
   Before reading the nodes, switch to 192 fractional bits if the
   working precision exceeds 128 bits or the selected order exceeds
   32. At order `n` the truncation formula has a factor `2^(-4n)`.
   A large magnitude bound or panel width can require a high order
   even when the absolute goal is modest.
3. Keep the finer grid for the rest of the solve. Switching grids
   costs no callbacks. Existing certified panels stay valid, and a
   precision retry still rebuilds the cover as usual.

The cutoff and promotion rules are heuristics. The complete root
enclosure, including table uncertainty and rounding, determines
success. A failed analytic probe still delegates to the chosen
[real fallback](FALLBACK.md).

## Why the goal alone is insufficient

The stress case integrates `2^32 exp(x)` on `[0, 1]`. Its exact value
is `2^32 (e − 1)`. At a 96-bit goal, selecting solely by goal left the
solve on the smaller grid. Raising working precision to 224 bits
still exhausted the 1,023-call budget. At a 112-bit goal the smaller
grid exhausted the budget without a precision increase. Promoting
when the required order exceeded 32 fixed both cases.

| Goal | Fixed 128, bits / calls | Fixed 192, bits / calls | Combined, bits / calls |
|---:|---:|---:|---:|
| 96 | 92 / 1,023 | 105 / 222 | 105 / 222 |
| 112 | 90 / 1,023 | 121 / 246 | 121 / 246 |

The [precision sweep](selection_limits.csv) includes both real
fallbacks and 120 configurations per build. The fixed 128-bit
build met 80 goals. The fixed 192-bit and combined builds each
met 114. For 116 combined solves the exact rational endpoints,
call counts, working precision and stopping reason matched the
fixed build at the final grid width. The four exceptions used
both grids near the pole at 111 and 112 requested bits. Their
endpoints differed, but all enclosed the exact integral and matched
the achieved bits and work of the fixed 192-bit solves.

The six remaining misses were exp at 154 and 155 bits and the pole
at 144 bits, each with both real fallbacks. These requests expose
the limit of the available orders. The [retention experiment](RETENTION.md)
tries to preserve a useful Gauss bound above that limit.

## Timing controls

Times are median microseconds per solve from the [first run](selection.csv).
All methods used the range fallback. Each row matched on achieved
bits, callback count and working precision. The 128-bit requests
compare against the fixed 192-bit grid. The [earlier sweep](FALLBACK.md)
measured the smaller grid's accuracy limit.

| Function | Goal | Achieved | Calls | Fixed 128 | Combined | Fixed 192 |
|---|---:|---:|---:|---:|---:|---:|
| exp | 80 | 88 | 25 | 278 | 281 | 427 |
| Nearby pole | 80 | 83 | 261 | 2,710 | 2,738 | 4,059 |
| Nearby branch cut | 80 | 90 | 241 | 2,447 | 2,497 | 3,743 |
| √x at zero | 80 | 80 | 1,433 | 14,762 | 14,945 | 22,419 |
| exp | 128 | 136 | 37 | — | 659 | 642 |
| Nearby pole | 128 | 131 | 369 | — | 6,223 | 6,018 |
| Nearby branch cut | 128 | 138 | 349 | — | 5,915 | 5,712 |
| √x at zero | 128 | 128 | 3,317 | — | 56,113 | 55,254 |

Across this run and the [repeat](selection_repeat.csv), the combined
build took 1.0–2.8% longer than fixed 128 at 80-bit goals and 1.1–3.6%
longer than fixed 192 at 128-bit goals. The median relative interquartile
ranges were 1.7% and 2.1%, so small timing differences are uncertain.
The combined timing executable occupied 2,392,896 bytes, compared
with 2,365,800 and 2,373,992 bytes for the fixed builds.

## Reproduction

From the repository root on Linux, choose an available logical CPU.

```sh
bash experiments/certified_calculus/gauss/run.sh 4 selection
```

The [runner](run.sh) checks the combined build at `-O3` and under
AddressSanitizer, builds both controls and runs the sweep and two
shuffled timing comparisons. It writes `selection_limits.csv`,
`selection/results.csv` and `selection_repeat/results.csv` under
`build/gauss/`. In the sweep, `table_bits` gives the grid width at the
end of the solve. In timing files, `dual` labels the combined build.

All 360 precision witnesses and 360 timing witnesses passed the
[independent checks](../measure.py). Timing used a 65,535-call limit,
nine rounds per run, fresh processes and a nominal 20 ms sample.
The host ran Linux x86-64 on an Intel Core i9-9980HK, logical CPU 4,
with Mojo 1.3.0 (421b1046).
