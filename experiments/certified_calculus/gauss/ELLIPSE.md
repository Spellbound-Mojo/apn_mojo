# Adaptive Bernstein ellipses for certified Gauss integration

**Try a second ellipse when the first one misses at maximum order.**
With a 155-bit goal for the integral of exp on `[0, 1]`, the experiment
reached 159 bits in 30 calls. The [previous rule](PLATEAU.md) stopped
at 154 bits after 1,301 calls with the range fallback. Both builds use
orders through 40 and the same 128-bit and 192-bit cells.

The option is experimental and off by default. The package API and
public integrator are unchanged.

## What changes in the proof

For a panel with midpoint `m` and half-width `h`, the analytic callback
must certify the [entire enclosing rectangle](README.md#what-a-caller-must-prove).
Its real and imaginary radii are `h(ρ + 1/ρ)/2` and `h(ρ − 1/ρ)/2`.
For an order `n` and a certified magnitude bound `M` on that box,
we use the bound `50 h M ρ^(−2n)` from
[Johansson, section 2](https://arxiv.org/pdf/1802.07942#page=2).

| Parameter | Real radius | Imaginary radius | Truncation bound |
|---|---:|---:|---:|
| ρ = 4 | 17h/8 | 15h/8 | 50 h M₄ / 2^(4n) |
| ρ = 8 | 65h/16 | 63h/16 | 50 h M₈ / 2^(6n) |

The larger box needs its own certificate. It can contain a pole or
cross a branch cut even if the smaller box is safe. The [rule](rule.mojo)
keeps the first proof if the second is refused or misses the local
allowance. Negative bounds and exceptions still propagate. The
selected order goes through the same enclosed nodes, weights,
arithmetic and final radius check. The grid promotion rule uses the
selected exponent, either `4n` or `6n`.

## Spending rule

Set `selection=Selection.first` on the experimental `Adaptive` or `RangeAdaptive`
rule. The comparison enables [retention](RETENTION.md) and the
two-sweep [monitor](PLATEAU.md) on both sides.

1. Start at ρ = 4. Stop searching if a usable order fits, if the
   small box cannot be certified or if the budget prevents reaching
   the largest order.
2. Reserve the cost of both certificates, the maximum order and the
   real fallback. This requires a cap of at least 43 calls for the
   range rule or 46 for Simpson at the root. A successful exp solve
   spends only two certificates and 28 node evaluations.
3. Below the root, first require evidence that a previous panel used
   retention or expansion. Allow enough remaining work for one split
   per level on this path, including the current level. Each split
   can need two full panels. This protects small budgets from a series
   of unsuccessful probes near a singularity.
4. Estimate the best gain assuming the same magnitude bound on the
   larger box. Doubling ρ then gains two bits per node. Skip the probe
   if that still falls short. This estimate only decides whether to
   spend a call. It could miss an unusually sharp second certificate.
5. Charge each actual callback to the shared budget. Count an upgrade
   only after a finite panel is computed with the new proof. Track both
   upgraded and retained panels when monitoring progress. The monitor
   still previews the smaller box since a larger box can pass the
   analytic test while node rounding prevents progress.

## Equal-budget results

The [paired data](ellipse.csv) repeat the original 21 integrand and
goal combinations across two real fallbacks and 27 budgets. The
workloads deliberately concentrate on the order limit. The aggregate
savings describe this sample.

| Group | Pairs | Goals at ρ = 4 | Goals with expansion | More bits | Same bits | Both gaps |
|---|---:|---:|---:|---:|---:|---:|
| Pilot | 546 | 97 | 211 | 180 | 346 | 20 |
| Additional | 546 | 162 | 351 | 302 | 237 | 7 |
| 65,535 calls | 42 | 24 | 39 | 28 | 14 | 0 |
| Total | 1,134 | 283 | 601 | 510 | 597 | 27 |

All 283 prior successes survived. Every complete result kept or
improved its whole-bit accuracy. Six radii grew, with a maximum
increase of 56.2% for the pole with Simpson fallback at a 152-bit
goal and 384 calls. Both runs delivered only 10 bits in that case.
Total calls fell from 762,320 to 226,799, a 70.2% reduction.

The first version probed every eligible panel. It spent eight extra
calls on a very loose certificate and lost a 40-bit Simpson goal
at 256 calls. Screening the potential gain recovered the goal.
Reserving both proofs and the real fallback in the split estimate
removed two remaining one-bit losses at 320 calls.

### Extra controls

The remaining 136 pairs cover delayed proofs, exact budget boundaries
and the transition to the precision limit. All 56 prior successes
survived and 42 more reached the requested accuracy. In 19 of these
pairs the result went from 137 to 135 bits for a 128-bit request.
The inflated exp bound already worked on the larger box, so the solver
finished in 34 calls before reaching the tighter strip. With a full
budget and a depth-eight certificate, the previous range solve took
20,183 calls. A separate callback that refuses wide boxes reproduced
the original result exactly.

## Table precision

The [width control](ellipse_widths.csv) changes the finer grid from
192 to 256 bits while keeping order 40 as the maximum, 16 guard bits
and a 65,535-call cap. Both real fallbacks gave the same results.

| Requested exp bits | 192-bit cells, bits / calls | 256-bit cells, bits / calls |
|---:|---:|---:|
| 155 | 159 / 30 | 159 / 30 |
| 187 | 187 / 38 | 198 / 38 |
| 188 | 188 / 114 | 199 / 38 |
| 189 | 188 / 571 | 200 / 38 |
| 192 | 188 / 571 | 203 / 38 |

At a 192-bit goal, the wider cells let order 36 finish in one panel.
The same order passed the truncation screen on the 192-bit grid but
the final radius fell short after rounding. The monitor returned a
plateau. The [grid comparison](GRIDS.md) measures the cost of that
extra precision at lower goals, with and without a middle grid.

## Timing

The [timings](ellipse_times.csv) compare the range fallback with a
65,535-call budget on the standard 128-bit and 192-bit grids. The
columns show achieved bits, calls and median milliseconds per solve.
Times compare equal requests. For the three largest gains on missed
goals, only the expanded solver reached the requested accuracy.

| Case | Goal | Fixed bits / calls | Expanded bits / calls | Fixed ms | Expanded ms |
|---|---:|---:|---:|---:|---:|
| exp | 80 | 88 / 25 | 88 / 25 | 0.268 | 0.265 |
| exp | 153 | 153 / 41 | 153 / 41 | 0.668 | 0.676 |
| exp | 154 | 154 / 208 | 159 / 30 | 3.324 | 0.476 |
| exp | 155 | 154 / 1,301 | 159 / 30 | 20.433 | 0.482 |
| exp | 192 | 154 / 1,303 | 188 / 571 | 20.649 | 9.166 |
| Nearby pole | 144 | 144 / 390 | 144 / 381 | 5.955 | 5.753 |
| Nearby pole | 152 | 147 / 23,827 | 153 / 927 | 372.900 | 14.209 |
| Nearby branch cut | 154 | 154 / 386 | 154 / 386 | 5.923 | 5.919 |
| Nearby branch cut | 155 | 154 / 65,535 | 155 / 450 | 1,029.368 | 6.838 |

The Linux x86-64 host ran Mojo 1.3.0 (421b1046) on an Intel Core
i9-9980HK. The [harness](compare.py) pinned fresh workers to logical
CPU 4 for nine shuffled rounds. All 162 witnesses passed. The median
relative interquartile range was 1.5%, with a maximum of 4.8%.

## Reproduction

On Linux, from the repository root, choose an available logical CPU.

```sh
bash experiments/certified_calculus/gauss/run.sh 4 ellipse
```

The [runner](run.sh) writes `ellipse.csv`, `ellipse_widths.csv` and
`ellipse/{samples,results}.csv` under `build/gauss/`. The
[comparison](ellipse.py) validates both policies against independent
rational references. It checks the reported radius, stop reason,
budget and unresolved panels separately. In the CSV, `certificates`
includes previews and expansions. `upgrades` counts finite panels
using ρ = 8. `radius_ratio` divides the new radius by the old one and
`same_witness` compares the complete reported result.

All 29 [panel tests](panel_checks.mojo) passed optimized and under
AddressSanitizer. The 19 public integration tests passed. With expansion
disabled, both the retention and plateau studies reproduced their
previous CSV files byte for byte.
