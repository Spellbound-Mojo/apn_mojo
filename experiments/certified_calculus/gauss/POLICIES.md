# Choosing between two certified Gauss panels

**Carry the guarded policy into the next experiment.** It met 1,543 of
2,102 requests, 26 more than the previous [ellipse policy](ELLIPSE.md).
It kept every previous success and every complete enclosure in this
sample. The public integrator and the experimental defaults are unchanged.

## Separate the order choice from the proof

The [research review](../ADAPTIVE_REVIEW.md) identified a tighter analytic
remainder for the same certificate. For a panel of half-width h, a
certified magnitude bound M and n nodes, write the remainder as
`C h M ρ^(−2n)`.
[Trefethen's equation 4.14](https://people.maths.ox.ac.uk/trefethen/CC.pdf#page=11)
and [FLINT's Theorem 1](https://flintlib.org/doc/algorithms/ball-arithmetic/integration.html)
allow `C = 64 ρ² / (15 (ρ² − 1))`. The [rule](rule.mojo) checks at compile
time that 5 is a valid upper bound for each supported ellipse, ρ = 4
and ρ = 8.

The original search tries ρ = 8 only when ρ = 4 misses at maximum
order and the work budget allows it. The cost comparison also considers
a second proof after a successful ρ = 4 screen on the whole interval.

1. Reserve the original nodes, a second certificate and the real fallback.
2. Estimate whether the larger ellipse could save a full order step
   (four nodes) at unchanged M. Skip the probe if the estimated gain
   is insufficient. A cheaper proof could be missed by this heuristic.
3. Charge a separate certificate on the larger rectangle. Require a
   feasible lower order. If the proof is refused or too expensive in
   nodes, use the first choice. Evaluate only the selected rule.
4. Below the root, keep the previous spending rules for subdivision.
   The actual enclosure of the whole integral determines success.

The first four policies cross the two choices of coefficient and
whether to compare costs. The fifth, `Selection.guarded`, spends calls
as if C were 50 but includes only the proved C = 5 remainder in the
result. It divides the analytic term by ten before adding it to the ball.
Node, weight and arithmetic uncertainty remain intact.

## Results at equal budgets

The [summary](policy_summary.csv) includes both real fallbacks. Each policy
saw 1,270 requests from the ellipse study, 20 more budget boundary cases,
774 smooth-function requests and 38 timing controls. Some controls
deliberately repeat earlier requests. These totals depend on this mix.

| Selection | Screen C | Remainder C | Goals met | Prior goals lost | Prior covers lost | Calls |
|---|---:|---:|---:|---:|---:|---:|
| First fit | 50 | 50 | 1,517 | 0 | 0 | 326,013 |
| Compare costs | 50 | 50 | 1,517 | 0 | 0 | 317,819 |
| First fit | 5 | 5 | 1,550 | 17 | 16 | 322,723 |
| Compare costs | 5 | 5 | 1,550 | 17 | 16 | 311,826 |
| Guarded | 50 | 5 | 1,543 | 0 | 0 | 312,061 |

Using 5 for both decisions gained 50 goals and lost 17. Near a pole,
at 136 requested bits with a 41-call cap, the newly affordable Gauss
panel left too little work to cover the other half. Scaled exp lost
precision retries under short budgets. At 188 bits for exp, a different
refinement sequence stalled at 187 bits. All reported finite enclosures
still passed independent checks.

Guarded selection spent fewer calls in 778 comparisons and more in none.
It used 631 more certificates overall. In 72 cases it returned fewer
whole bits than the baseline, always meeting the requested goal. For
example, on the nearby pole at 152 requested bits, it reached 152 bits
in 725 calls. First fit reached 153 in 927 calls.

## Timing the range fallback

[Median times](policy_times.csv) are in microseconds for equal requests.
The complex case uses a full complex enclosure of exp for each proof.
All timed cases used a 65,535-call cap.

| Case | Goal | First fit calls | Guarded calls | First fit µs | Guarded µs |
|---|---:|---:|---:|---:|---:|
| exp | 80 | 25 | 18 | 274 | 188 |
| exp | 112 | 33 | 26 | 364 | 431 |
| exp | 128 | 37 | 26 | 634 | 430 |
| exp | 153 | 41 | 30 | 703 | 492 |
| exp | 155 | 30 | 30 | 494 | 492 |
| complex | 128 | 37 | 26 | 645 | 450 |
| scaled exp | 96 | 222 | 200 | 3,785 | 3,394 |
| nearby pole | 152 | 927 | 725 | 14,642 | 11,439 |
| nearby branch cut | 155 | 450 | 390 | 7,058 | 6,114 |

At 112 bits the guarded policy chose 24 nodes at ρ = 8. The exponent
6 × 24 triggered promotion to the 192-bit grid. The first fit used 32
nodes at ρ = 4 on the 128-bit grid. The smaller node count cost 18%
more time. This is a second test case for [delayed promotion](GRIDS.md)
alongside the jump at 177 bits.

## Reproduce

From the repository root on Linux, choose a logical CPU and run

```sh
bash experiments/certified_calculus/gauss/run.sh 4 policies
```

The [runner](policies.py) writes the full paired data to
`build/gauss/policies.csv`, the group totals to `policy_summary.csv` in
the same directory and timing samples and results under `policies/`.
It checks the exact reported endpoints against independent rational
references and rejects lost goals or coverage in cost-only and guarded
selection. The original 1,270 controls matched the recorded ellipse
study on goals, reached bits, work, precision and expansion counts.

The Linux x86-64 host ran Mojo 1.3.0 (421b1046) on an Intel Core
i9-9980HK. All 10,510 results matched on a repeated sweep. The timing
run checked 1,045 witnesses across 11 shuffled rounds on logical CPU 4.
All 39 panel tests passed optimized and under AddressSanitizer.
