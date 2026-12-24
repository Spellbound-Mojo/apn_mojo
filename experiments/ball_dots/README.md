# Certified Ball dot products

The [dot kernel](../../src/apn_mojo/ball/_dot.mojo) encloses
`initial + sum(x[i] * y[i])` inside the
[hypergeometric series](../../src/apn_mojo/ball/_hypergeometric.mojo).
The decision to extend it depends on enclosure quality and on the time
saved in a public call to `ball.hyp2f1`. No public API changes.

## Accumulation and error

The previous fixed-point kernel handled up to 128 bits. Above that, it
rounded each Ball multiplication and addition separately. An initial
experiment accumulated midpoint products in the exact Float accumulator.
That helped on medium precisions but cost more on short sums and at
2,048 bits. The fixed-point kernel can bound the effect of discarded bits
in the radius, with predictable temporary storage.

For working precision `p`, the kernel now keeps `W = 2*p + 64` bits
below the largest exponent bound `E`. The bound includes the initial
midpoint and the sum of each pair's exponents. The unit is `2**(E-W)`.
The following facts make the enclosure possible.

- Two inputs of up to 1,024 bits multiply exactly in at most 32
  64-bit limbs. The limit keeps both factors within the existing
  [Integer multiplication](../../src/apn_mojo/integer/_limbs.mojo)
  base case. Two one-limb inputs use a UInt128 product.
- Each magnitude contributes fewer than `2**W` units. Positive and
  negative sums each reserve a carry limb for up to `2**63` terms
  including the initial value.
- Alignment and addition share a limb loop. If a magnitude loses
  nonzero bits, the discarded fraction is less than one unit. The
  kernel adds one whole unit to the radius for that term. This also
  covers products entirely below the unit.
- Each pair contributes an upward bound for
  `abs(mx)*ry + abs(my)*rx + rx*ry`. The final subtraction is exact.
  Rounding the resulting midpoint to nearest adds half an ulp when
  inexact. The input radius of the initial value also carries through.

The general Ball arithmetic handles larger precisions, zero factors,
nonfinite values and exponent bounds too close to the format limits.
A wide exponent spread can make the fixed-point enclosure loose after
cancellation. The unit bounds absolute error even when relative accuracy
is low.

The [regression tests](../../tests/test_ball_dots.mojo) include the
smallest positive radius `r`. Squaring the interval centered at 1 must
produce an upper endpoint at least `1 + 2*r + r*r`. In `05295ef`,
subtracting 60 fractional bits from the exponent sum of `r*r` could
overflow and hide the two larger terms. The [shared radius calculation](../../src/apn_mojo/ball/_radius.mojo)
now compares raw exponent sums first and handles distant terms before
subtracting their exponents.

## Measurements

The [worker](bench.mojo) times prebuilt inputs and the public
`ball.hyp2f1(1, 1, 2, 5/8)` using Ball arguments. Each sample warms up,
then uses a pilot to target 10 ms. The timer includes one accuracy query
per result. Construction and conversion to exact rational endpoints
are outside the timer. The [driver](compare.py) shuffles 23 workloads
and randomizes build order in each of 11 paired rounds on one logical
CPU. All 506 returned intervals enclosed the independent references.

For dots the driver forms all four products of each pair of rational
endpoints and sums their minima and maxima separately. The `exact`
inputs have zero radii. The `bounded` inputs have positive radii and
the `decay` inputs also halve the scale of the first factor at each step.
For the public function the driver sums the first `N = 2*p + 32` terms of
`sum(x**k / (k+1))` at `x = 5/8` and bounds the remaining positive series
by `x**N / ((N+1)*(1-x))`.

The [results](results.csv) compare against `05295ef` on Linux x86-64
with a Core i9-9980HK and Mojo 1.3.0 (421b1046). Timings are median
microseconds. Speedups are medians of paired before/after ratios.
Width ratios divide the new interval width by the previous one.

| Bits | 64-term decaying dot | Dot width ratio | Public hyp2f1 |
|---:|---:|---:|---:|
| 53 | 1.11× | 1.000 | 1.00× |
| 96 | 1.10× | 1.000 | 1.00× |
| 128 | 1.11× | 1.000 | 1.09× |
| 192 | 3.40× | 0.037 | 1.10× |
| 256 | 3.09× | 0.037 | 1.08× |
| 512 | 2.14× | 0.037 | 1.07× |
| 1,024 | 1.40× | 0.037 | — |

The public function does additional work and uses guard bits internally.
Its 128-bit call already benefits from the wider kernel. The final
interval widths for this function changed by less than 0.001%. The
1,025-bit and 2,048-bit dot controls used the general algorithm in both
builds.

## Reproduce

From the repository root on Linux, select an available logical CPU.

```sh
set -eu
here=experiments/ball_dots
out=$(mktemp -d)
git archive 05295ef src | tar -xf - -C "$out"
for variant in before after; do
    include=src
    if [ "$variant" = before ]; then include="$out/src"; fi
    pixi run --locked mojo build -j3 -O3 --Werror --fp-mode=contract=off \
        -I "$include" "$here/bench.mojo" -o "$out/$variant"
done
taskset -c 2 python3 "$here/compare.py" "$out/before" "$out/after" > "$out/results.csv"
```
