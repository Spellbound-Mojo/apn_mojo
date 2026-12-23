# When repeated Gauss panels stop helping

**Keep early stopping opt-in.** For exp on `[0, 1]` with a 155-bit goal,
the range fallback returned 154 bits after 1,301 calls. Uninterrupted
[retention](RETENTION.md) used 65,535 calls for the same whole-bit
accuracy and a slightly tighter enclosure. Both results fell short of
the goal. The early result has its own experimental stop reason,
`plateau`. It makes no claim about what further work could achieve.

## What the monitor checks

The [experimental rule](rule.mojo) uses the package's [existing tree](../../../src/apn_mojo/calculus/integration.mojo).
The public integrator compiles out the monitor. Its stop reasons and
defaults are unchanged. The experiment runs with `keep_wider=True`
and a patience of two sweeps. The baseline uses the same options with
monitoring disabled.

1. Start with a complete enclosure of the whole integral. Give goal
   completion, budget exhaustion and scheduled precision retries priority.
   Ignore low working precision and unresolved candidate panels. Reset
   progress and discard any saved preview when rebuilding the tree.
2. Compare radii when the number of leaves doubles. Count a quiet sweep
   only if the rule retained another maximum-order bound, the absolute
   accuracy in whole bits stayed the same and the radius decreased by
   less than one eighth. A larger gain or a sweep without new retention
   resets the count.
3. After two consecutive quiet sweeps, test a descendant of the leaf
   selected for the next split. Start at the midpoint and take a box to
   its right. Estimate the depth by allowing two 40-node panels and two
   certificates per split across the current leaves. Include a partially
   affordable level because some panels cost less. Skip the preview
   when fewer than 41 calls remain.
4. Ask for the usual analytic certificate on that box. Charge the
   callback to the solve and evaluate no quadrature nodes. A refusal
   leaves the solver running. If an order fits, save its proof and
   suspend the monitor until that exact box is requested or precision
   changes. This allows one pending certificate. The ordinary rule
   still checks the node budget and bounds all rounding errors.
5. If the preview gives a valid bound that still misses the local
   allowance at maximum order, return the best complete enclosure found
   so far. Only the usual test on the whole radius can report success.

The preview tests one path. A different descendant could have a better
certificate, and the solver may never visit a promising box. The
thresholds are spending heuristics. The enclosure itself remains
certified under the [callback contract](README.md#what-a-caller-must-prove).

## Equal budgets

The [comparison](plateau.csv) repeats the 21 integrand and goal
combinations, 27 budgets and two real fallbacks from the retention
study. All 1,134 baseline stop reasons, bit counts and call counts
matched that study. Across both policies the same 283 goals succeeded,
27 solves had an unresolved panel and every finite result had the
same whole-bit accuracy. The 1,087 results outside the 47 early
stops matched exactly, including the witness endpoints.

| Group | Pairs | Goals met | Early stops | Baseline calls | Monitored calls | Wider results |
|---|---:|---:|---:|---:|---:|---:|
| Pilot | 546 | 97 | 11 | 86,945 | 86,418 | 0 |
| Additional | 546 | 162 | 24 | 236,470 | 203,550 | 18 |
| 65,535 calls | 42 | 24 | 12 | 1,189,407 | 472,352 | 12 |
| Total | 1,134 | 283 | 47 | 1,512,822 | 762,320 | 30 |

The largest radius increase was 6.93%. The total call reduction of
49.6% reflects the deliberately difficult workload mix. Most savings
came from full-budget cases. Neither result estimates typical usage.

## Delayed certificates

The [controls](limits.mojo) integrate exp with a 128-bit goal.
`delayed` refuses wide boxes. The other three give a valid bound
inflated by 2⁴⁸ until the imaginary extent drops to 2⁻⁴, 2⁻⁶ or 2⁻⁸.
These cases test whether an apparent plateau can hide a later gain.

| Range fallback at 65,535 calls | Uninterrupted bits | Two quiet sweeps alone | With preview | Calls with preview |
|---|---:|---:|---:|---:|
| Refusal on wide boxes | 137 | 137 | 137 | 192 |
| Tighter at depth 4 | 137 | 137 | 137 | 1,222 |
| Tighter at depth 6 | 137 | 106 | 137 | 5,015 |
| Tighter at depth 8 | 137 | 106 | 137 | 20,183 |

Across both fallbacks the unguarded stop lost four of eight goals.
The preview preserved all eight. Another 28 comparisons in the
`tight` group include the budgets immediately around the first range
successes. All 13 reachable goals survived. Rounding the estimated
depth down had stopped too soon at 5,150 calls. Rounding up and
reusing the saved certificate preserved success at exactly 5,014
and 20,182 calls. A deeper preview can cost one extra call when the
solver finishes before reaching the saved box.

## Timing

The [timing results](plateau_times.csv) use the range fallback with a
65,535-call cap. Times are medians in milliseconds. Both methods reached
the bit count shown. A result below the request still encloses the
integral.

| Case | Goal | Bits | Baseline calls | Monitored calls | Baseline ms | Monitored ms |
|---|---:|---:|---:|---:|---:|---:|
| exp | 154 | 154 | 208 | 208 | 3.39 | 3.36 |
| exp | 155 | 154 | 65,535 | 1,301 | 1,065.41 | 20.81 |
| Nearby pole | 144 | 144 | 390 | 390 | 6.02 | 6.09 |
| Nearby pole | 152 | 147 | 65,535 | 23,827 | 1,053.31 | 382.00 |
| Nearby branch cut | 155 | 154 | 65,535 | 65,535 | 1,041.03 | 1,037.39 |

At the missed goals, exp finished 51.2× faster and the pole 2.76×
faster. For the branch cut a promising preview kept the solver running
to the cap. The other differences were within the observed timing spread.
These gains measure how quickly the solver returns a partial accuracy
result. They do not make a 155-bit exp result available.
The [ellipse experiment](ELLIPSE.md) reaches that goal by asking
for a certificate on a larger rectangle.

The Linux x86-64 host ran Mojo 1.3.0 (421b1046) on an Intel Core
i9-9980HK. The [timing harness](compare.py) pinned fresh workers to
logical CPU 4 for nine shuffled rounds. All 90 witnesses passed. The
median relative interquartile range was 2.4% and the maximum was 2.7%.

## Reproduction

On Linux, from the repository root, choose an available logical CPU.

```sh
bash experiments/certified_calculus/gauss/run.sh 4 plateau
```

The [runner](run.sh) builds the 128-bit and 192-bit grids through
order 40 and runs the [panel checks](panel_checks.mojo) optimized and
under AddressSanitizer. It writes `build/gauss/plateau.csv` and timing
samples and results under `build/gauss/plateau/`.

The 24 panel tests and 19 public integration tests passed optimized
and under AddressSanitizer. The public solver's [stress trace](../stress.mojo)
matched the previous implementation byte for byte over 184,213 lines.

The [comparison script](plateau.py) checks each finite witness against
an independent rational enclosure or exact integral. It verifies the
goal using the reported endpoints, enforces call limits and checks
unresolved panels separately. `radius_ratio` is the monitored radius
divided by the baseline radius, rounded to nine decimal places.
`same_witness` compares the full report including the stop reason,
precision and call count. The `blind` rows deliberately disable the
preview to expose premature stops.
