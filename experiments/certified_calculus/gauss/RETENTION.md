# Preserving a Gauss bound above the order limit

**Keep this option experimental.** Across 1,134 paired solves, retaining
a wider Gauss enclosure raised the number of completed goals from
194 to 283. Every previous success survived. In 34 short-budget cases
the resulting integral was less accurate, even though the new bound
improved an individual panel. The public solver is unchanged.

## When to try another bound

The [experimental rule](rule.mojo) defaults to strict order screening.
Set `keep_wider=True` when constructing `Adaptive` or `RangeAdaptive`
to try the following policy. Both variants share the existing adaptive
tree and [two table precisions](SELECTION.md).

1. Use the usual Gauss rule when any available order meets the local
   truncation allowance. If the proof fails or the budget alone prevents
   reaching the required order, use the usual real fallback.
2. If even the highest order misses the allowance, keep its rigorous
   error bound. Evaluate the real fallback first. Reuse the analytic
   proof and proceed only if every node still fits in the budget.
3. For a finite real enclosure on a child, reserve another order's
   worth of calls for its sibling. Screen the predicted error against
   what real subdivision might achieve with the remaining calls.
   A missing real enclosure bypasses these two checks.
4. Evaluate all nodes and include node, weight, arithmetic and
   truncation errors. Keep the result only if it is finite and tighter
   than the real enclosure, or if it closes a gap. A failed node
   leaves the real evidence intact. Exceptions still propagate.

The spending estimate uses the remaining calls `r` after the real
fallback. For the range rule the predicted Gauss error must beat the
real radius divided by `1 + floor(r/2)`. For Simpson the divisor is
`(1 + floor(r/4))^5`. A range split takes two calls. With cached
endpoints, a normal Simpson split takes four. The fifth power models
a slowly varying fourth derivative whose enclosure width shrinks
linearly with panel width. **These are heuristics.** Neither estimate
participates in the proof. The complete root radius alone determines
goal success.

## Equal-budget comparison

The [paired results](retention.csv) cover 21 integrand and goal
combinations, both real fallbacks and 27 budgets. Each pair uses
the same callbacks, table and call cap. The first 13 budgets were
used to develop the spending check. Another 13 and the full cap
then tested it. These deliberately difficult cases emphasize the
order limit and do not estimate the success rate on typical inputs.

| Budgets | Pairs | Strict goals | Retention goals | More bits | Same bits | Fewer bits | Both had gaps |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pilot | 546 | 72 | 97 | 202 | 312 | 12 | 20 |
| Additional | 546 | 107 | 162 | 305 | 212 | 22 | 7 |
| 65,535 calls | 42 | 15 | 24 | 23 | 19 | 0 | 0 |
| Total | 1,134 | 194 | 283 | 530 | 543 | 34 | 27 |

All 34 losses occurred with 96–401 calls, split evenly between
the nearby pole and the square-root branch cut. The largest loss
was 17 bits. With a 320-call cap and a 152-bit request for the pole,
Simpson fallback delivered 12 bits under strict screening and −5
with retention. A negative bit count denotes an absolute radius
greater than one. The calls spent improving some panels left too few
for the rest of the interval.

The following examples use the **range fallback** and 1,023 calls.
The pole and branch cut lie outside the real interval. The exponential
uses `[0, 1]`. A result below the goal is a complete enclosure returned
at the call limit.

| Case | Goal | Strict bits | Retention bits | Calls with retention |
|---|---:|---:|---:|---:|
| exp | 154 | 12 | 154 | 208 |
| exp | 155 | 9 | 154 | 1,023 |
| exp | 192 | 9 | 154 | 1,023 |
| Nearby pole | 144 | −2 | 144 | 390 |
| Nearby branch cut | 155 | 10 | 154 | 1,023 |
| exp, loose proof | 48 | 9 | 44 | 1,023 |

The `loose`, `marginal` and `vacuous` controls multiply the same valid
exp magnitude bound by 2^110, 2^139 and 2^200. The integral does not
change. In the loose 48-bit case, a preliminary policy that only
required improving the current panel missed a Simpson goal.
The remaining-budget screen preserved the strict result of 48 bits
in 774 calls. The `scaled` case changes the integrand itself to
`2^32 exp(x)`.

## Runtime and remaining problem

The [first timing run](retention_times.csv), [repeat](retention_times_repeat.csv)
and [third run](retention_times_check.csv) used the same 1,023-call cap.
Median times below are ranges across runs in milliseconds. The median
relative interquartile ranges within runs were 41%, 1.3% and 86%.
Use these timings to identify large differences only.

| Range fallback | Goal | Strict ms | Retention ms |
|---|---:|---:|---:|
| exp | 154 | 6.29–11.44 | 3.62–6.70 |
| exp | 155 | 4.54–8.52 | 17.23–31.35 |
| Nearby pole | 144 | 11.20–20.90 | 6.44–11.65 |
| Nearby branch cut | 155 | 2.62–4.74 | 15.46–30.57 |

Extra evaluations can be expensive when the goal remains out of reach.
For exp at 155 bits, raising the cap from 1,023 to 65,535 calls
increased the number of retained range-fallback panels from 22 to
1,321. Both runs delivered 154 bits. The [plateau study](PLATEAU.md)
tracks progress on the whole integral and tests a smaller box
before stopping repeated maximum-order work.

## Reproduction

From the repository root on Linux, choose a free logical CPU.

```sh
bash experiments/certified_calculus/gauss/run.sh 4 retention
```

The [runner](run.sh) generates both tables through order 40, runs the
[panel tests](panel_checks.mojo) optimized and under AddressSanitizer,
then writes the paired study and three timing runs to `build/gauss/`.
The [checker](retention.py) validates finite witnesses against exact
fractions or rational enclosures of exp. It checks the reported
subinterval and budget for gaps separately. The CSV field `retained`
counts panels that took a wider Gauss bound in preference to the
real fallback. `same_witness` compares the complete reported evidence
including stop reason, calls and precision.

The host ran Mojo 1.3.0 (421b1046) on Linux x86-64 with an Intel Core
i9-9980HK. The timing runs used logical CPU 4, nine shuffled rounds
per run and fresh processes. All 864 timing witnesses passed.
All 120 strict results from the preceding combined-grid sweep agreed
exactly with the executable built before this experiment.
