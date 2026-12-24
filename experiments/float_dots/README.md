# Round-once Float and Complex dot products

[Float dot](../../src/apn_mojo/float/_reductions.mojo) can combine many
small products before updating the general exact accumulator.
[Complex dot and vdot](../../src/apn_mojo/complex/_reductions.mojo)
prepare views of the two components once and use the same Float code.
For inputs `a + ib` and `c + id`, dot accumulates `ac − bd` and
`ad + bc`. Conjugating the left input changes the signs of the two
terms containing `b`. The two streams for each component feed a single
exact total, rounded once at the end. Mixed real inputs use one stream
per component. Rational factors retain their exact common denominator.

## How the partial stays exact

The [Ozaki II paper](https://arxiv.org/pdf/2609.37693) motivated testing
how much useful work fits in a fixed-width accumulator. Here the shared
binary scale applies only to terms that fit without losing bits. The lane
scheduler still controls partitioning, and existing preflight checks handle
formats, special values and signed zeros.

For a chunk of `n` terms, reserve a sign bit and
`max(1, ceil(log2(n)))` carry bits in an Int128. Call the remaining width
`B`. A product of two inline significands of precisions `p` and `q`
has magnitude strictly below `2^(p+q)`. It can enter the partial if
its scale exceeds or equals the partial's unit exponent and the required
left shift is at most `B − p − q`. The first eligible product uses half
of this shift allowance to leave room on both sides. Every aligned term
is strictly smaller in magnitude than `2^B`, so every partial has
magnitude below `n * 2^B <= 2^127`. Negation is safe too.

A product outside the window goes directly to the exact accumulator at
its own scale. The window remains usable for later terms. Two significands
of up to 128 bits can also multiply into a full UInt256. Wider products
use Integer. These paths can coexist in one chunk, including when the
exponents are far enough apart to require sparse storage.

## Measurement

The [worker](bench.mojo) times public operations on prebuilt batches using
one APN thread. Each sample warms up and uses a pilot to target 10 ms of
repeated calls. Input generation and result checks are outside the timer.
For precision `p`, each input is a signed `p`-bit integer scaled by
`2^(delta-p)`, where `delta` ranges from `−spread` to `+spread`.
The [driver](compare.py) sums integer products at a common scale, rounds
each component once to nearest even and checks the exact rational value
returned by each build.

The [results](results.csv) compare `f592563` with the new implementation
on a Core i9-9980HK running Linux x86-64 with Mojo 1.3.0 (421b1046).
Each of 11 rounds shuffles 12 input families and randomizes build order
within each pair. All 792 operation results matched the independent
reference. Speedups are medians of paired before/after ratios. The
microsecond columns report each build's median separately.

| Length | Bits | Spread | Right input | Float dot | Complex dot | Complex vdot |
|---:|---:|---:|---|---:|---:|---:|
| 16 | 53 | 3 | Direct | 1.21× | 6.73× | 6.73× |
| 1,024 | 53 | 3 | Direct | 2.36× | 15.37× | 15.49× |
| 1,024 | 53 | 3 | Reversed | 2.36× | 14.90× | 15.05× |
| 1,024 | 53 | 240 | Direct | 1.06× | 8.46× | 8.49× |
| 1,024 | 128 | 3 | Direct | 1.23× | 7.51× | 7.72× |
| 1,024 | 257 | 3 | Direct | 0.97× | 5.38× | 5.39× |
| 4,096 | 53 | 3 | Direct | 2.45× | 15.66× | 15.91× |

Float benefits most when many products share a narrow exponent range.
At 257 bits every product uses Integer. The paired ratio of 0.974
indicates a 2.7% slowdown in Float dot. A follow-up with 21 rounds
measured 0.980× at both 1,024 and 4,096 terms. Its 1,024-term 53-bit
control measured 2.32×. Complex benefits even at 257 bits because
preparing the component views once avoids repeated work per element.
A separate pilot with the original per-product arithmetic confirmed
that reusing the views accounts for most of the Complex gain.

The [parity check](parity.mojo) also compares values, statuses and errors
between builds. Its 5,003 records cover all pairs of Complex values built
from seven representative components, including signed zeros, infinities
and NaN, plus mixed precisions, exact real operands, five rounding modes,
incompatible formats and empty inputs. The [functional tests](../../tests/test_dots.mojo)
check boundary products, cancellation across large exponent gaps, traps
and parallel reductions.

## Reproduce

Run from the repository root on Linux. Choose an available logical CPU
for the benchmark. Both builds use the same worker and parity check.

```sh
set -eu
here=experiments/float_dots
out=$(mktemp -d)
git archive f592563 src | tar -xf - -C "$out"
for variant in before after; do
    include=src
    if [ "$variant" = before ]; then include="$out/src"; fi
    for program in bench parity; do
        pixi run --locked mojo build -j3 -O3 --Werror --fp-mode=contract=off \
            -I "$include" "$here/$program.mojo" -o "$out/$program-$variant"
    done
    "$out/parity-$variant" > "$out/$variant.log"
done
cmp "$out/before.log" "$out/after.log"
taskset -c 2 python3 "$here/compare.py" "$out/bench-before" "$out/bench-after" > "$out/results.csv"
```
