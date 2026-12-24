# Exact Integer products in batch reductions

The [lane kernels](../../src/apn_mojo/batch/_exact_reduce.mojo) implement
`dot` and the second moment used by [statistics](../../src/apn_mojo/batch/statistics.mojo)
with one checked accumulator. The [Ozaki II study](https://arxiv.org/pdf/2609.37693#page=4)
motivated checking the range of partial sums. These CPU reductions keep
the original input values and use no residue conversion.

A product of two signed 64-bit inputs has magnitude at most 2^126.
Two such products can already overflow a signed 128-bit sum. The kernel
checks each addition before performing it, keeping the partial in
[−(2^127 − 1), 2^127 − 1] so conversion can safely negate it. When the
next term would exceed that range, the kernel transfers the partial
to an arbitrary-precision Integer and starts a new partial. Wider
operands use the existing fused Integer multiply-add, which can reuse
the sum’s storage and avoid allocating a separate product. One wide
pair leaves the other pairs eligible for native multiplication.

A preliminary scan can bound every partial by the length times the two
largest operand magnitudes, one per input. This requires a second pass
and can reject a chunk after just one outlier. The implementation uses
one pass. Plain sums retain their cheaper bound since fewer than 2^63
terms of magnitude below 2^64 fit. Each sparse chunk groups its fill
values by count. Variance still forms the exact numerator `n*Q - S*S`
after merging the chunks.

## Measurement

The [worker](bench.mojo) calls `sum`, `dot` and `mean_variance` on already
constructed batches with one APN thread. Timings include lane planning,
arithmetic, conversions within the reduction and finalization. Each
sample warms the operation, measures a pilot and targets 10 ms of
repeated calls. Input construction, process startup and checking the
exact results are outside the timer.

The [driver](compare.py) checks the reported integers and rational
components with Python integers and fractions. It computes variance
from centered deviations. Eleven extra lengths cover small inputs and
chunk boundaries. In each of 15 rounds the driver shuffles the 24
workloads and randomizes the order of the two builds for each pair.
The [results](results.csv) report median microseconds and the median
of paired before/after ratios. Ratios above one favor the new kernel.

## Results

On a Core i9-9980HK running Linux x86-64 with Mojo 1.3.0 (421b1046),
all 528 boundary checks and 2,160 timed results matched the independent
references. These speedups compare 16,384-element batches against
`bc661b6`. They describe individual input families.

| Inputs | Sum | Dot | Mean and variance |
|---|---:|---:|---:|
| Signed 16-bit | 1.24× | 1.72× | 2.86× |
| Up to 52 magnitude bits | 1.24× | 6.96× | 7.70× |
| Near 2^62 | 1.13× | 3.38× | 5.58× |
| Signed limits | 1.16× | 3.08× | 2.15× |
| Every 101st pair wide | 1.08× | 2.58× | 3.69× |
| Wide throughout, up to 180 bits | 1.01× | 1.49× | 1.41× |
| Reversed first input, signed 16-bit | 1.24× | 1.79× | 2.89× |
| Near UInt64.max, alternating zero and negative multipliers | 1.22× | 1.43× | 2.50× |

The small batches benefit less. With 16 signed 16-bit values, the
paired ratios were 1.06× for dot and 1.11× for mean and variance.
For inputs near the signed limit the accumulator must transfer partial
sums frequently. In the all-wide case the fused fallback accounts for
the dot improvement because no pair qualifies for native multiplication.

## Reproduce

Run from the repository root on Linux with an available logical CPU.
Only the package under test differs between the two builds.

```sh
set -eu
here=experiments/integer_reductions
out=$(mktemp -d)
git archive bc661b6 src | tar -xf - -C "$out"
for variant in before after; do
    include=src
    if [ "$variant" = before ]; then include="$out/src"; fi
    pixi run --locked mojo build -j3 -O3 --Werror --fp-mode=contract=off \
        -I "$include" "$here/bench.mojo" -o "$out/$variant"
done
taskset -c 2 python3 "$here/compare.py" "$out/before" "$out/after" > "$out/results.csv"
```
