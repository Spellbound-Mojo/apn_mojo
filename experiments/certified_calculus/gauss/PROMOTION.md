# Delaying Gauss grid promotion

**Use delayed promotion with the [guarded selector](POLICIES.md) in
further experiments.** For exp on [0, 1], the median time fell 35% at
112 bits and 25% at 177 bits. Both comparisons used identical arithmetic
precision, quadrature orders and callback counts. This option leaves
the public integrator unchanged.

## When the smaller grid is worth trying

Set `delay_grid=True` on the experimental panel rule. Choose the initial
grid at the requested goal plus eight bits. The default arithmetic
precision still uses 16 guard bits. Before decoding the first root panel
that fits the truncation allowance, consider the cost of using a wider
grid. For width w, goal g and n nodes, try the smaller grid when

`n C h M 2^(−w) ≤ 2^(−g)`.

This estimates the effect of n terms with uncertainty on the scale of
the cell width, using the certified magnitude M, half-width h and the
order screening factor C. The [rule](rule.mojo) cancels the ellipse
exponent in the existing screening bound to do the comparison exactly.
The estimate is a scheduling heuristic. The solver still encloses each
node, weight and function evaluation, includes rounding and truncation,
and checks the complete integral radius.

A large scale, a precision retry, a retained panel or a subdivision
uses the previous promotion rule. A grid can only get wider during
the solve. No proof or node is evaluated twice to compare grids.

## Equal-budget results

The [sweep](promotion_summary.csv) compared 2,608 requests with both real
fallbacks, grids of 128, 192 and 256 bits, and orders through 40. Both
policies met 1,973 goals and left the same 27 gaps. Every comparison
matched on stop reason, working precision and calls. Each policy used
513,351 calls, including 23,296 certificates. In 52 comparisons the
smaller cells reduced spare accuracy by one to three whole bits. All
52 met the requested accuracy.

The [timings](promotion_times.csv) compare the two policies within the
same run. The complex case uses a complex enclosure of exp for its proof.

| Case | Goal | Grid before / after | Achieved bits before / after | Calls | Before µs | After µs |
|---|---:|---:|---:|---:|---:|---:|
| exp | 112 | 192 / 128 | 124 / 123 | 26 | 497 | 321 |
| exp | 115 | 192 / 128 | 127 / 124 | 26 | 474 | 327 |
| exp | 176 | 192 / 192 | 186 / 186 | 34 | 648 | 649 |
| exp | 177 | 256 / 192 | 186 / 186 | 34 | 873 | 656 |
| exp | 178 | 256 / 192 | 186 / 186 | 34 | 887 | 654 |
| exp | 179 | 256 / 256 | 186 / 186 | 34 | 885 | 889 |
| complex | 177 | 256 / 192 | 186 / 185 | 34 | 900 | 673 |

For exp the transitions now occur at 116 and 179 bits. These thresholds
depend on the function and interval. The scaled-exp controls still
promoted when the magnitude bound required it.

## Reproduction

From the repository root on Linux, choose an available logical CPU.

```sh
bash experiments/certified_calculus/gauss/run.sh 4 promotion
```

The [comparison](policies.py) writes `promotion.csv`,
`promotion_summary.csv` and `promotion/{samples,results}.csv` under
`build/gauss/`. Two sweeps produced identical data. All 41 panel tests
passed optimized and under AddressSanitizer. Timings use the second
run after the sanitizer finished, with 396 checked witnesses in
11 shuffled rounds on CPU 4 of an Intel Core i9-9980HK running Linux
x86-64 and Mojo 1.3.0 (421b1046).
