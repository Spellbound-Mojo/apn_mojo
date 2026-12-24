# Certified Gauss–Legendre integration on a single panel

The public [adaptive integrator](../../../src/apn_mojo/calculus/integration.mojo)
now accepts `analytic_bound=proof` with either real fallback. See the
[example](../../../docs/examples/integrate_analytic.mojo) and
[API review](API_REVIEW.md). The historical experiments below use the
same [screening, summation and fallback code](../../../src/apn_mojo/calculus/_gauss.mojo)
as the package. The comparison settings, plateau monitor and mapped
node evaluation remain experimental.

The [scheduling comparison](SCHEDULING.md) measures how a second
proof can recover a cheaper order under a tight call limit. It also
compares [order selection on unequal pieces](SCHEDULING.md#unequal-breakpoints)
and the cost of reserving calls for fallback.
The [subdivision comparison](COVERAGE.md) tests how soon the same
solver encloses the entire interval near a pole or branch cut.

The package includes certified cells for orders 4 through 40 in steps
of four on 128-, 192- and 256-bit grids. To check the committed table
against the generator and verify all even moments, run from the root
of the repository. Omit `--check` to regenerate the table.

```sh
python3 experiments/certified_calculus/gauss/table.py \
    src/apn_mojo/calculus/_gauss_table.mojo \
    --max-order 40 --wide-bits 192 --wide-bits 256 --check
```

**Keep this opt-in.** With a cheap bound on an analytic extension,
one Gauss panel can replace thousands of Simpson panels at high
accuracy. Simpson won all three 12-bit comparisons. The
[experiment](rule.mojo) leaves the public API unchanged and uses
the package's existing solver for fallback. The [adaptive comparison](PANELS.md)
tests the same certificate on individual panels when the first box fails.
The [derivative-free version](FALLBACK.md) uses a range enclosure
when no certificate is available and tests larger tables.
The [combined build](SELECTION.md) chooses between two precisions
without changing the public solver.
The [retention study](RETENTION.md) tests spending extra calls on
a complete Gauss bound when every available order misses its allowance.
The [plateau study](PLATEAU.md) tests when to stop repeating that work.
The [ellipse study](ELLIPSE.md) tests a second analytic domain when
the original bound misses the goal even at maximum order.
The [grid comparison](GRIDS.md) measures the accuracy, runtime and
binary size of two ways to add 256-bit cells to that solver.
The [policy comparison](POLICIES.md) tests whether a second proof can
save nodes and when a sharper remainder should affect order selection.
The [promotion study](PROMOTION.md) measures when those nodes can use
the smaller certified grid without changing arithmetic precision.
The [node profile](NODES.md) compares scalar evaluation with `vmap`
at one, two and four workers.

## What a caller must prove

The experiment accepts the existing real integrand and fourth derivative
plus a separate callback with this signature.

```mojo
comptime Certificate = def(ComplexBall, /, *, context: BallContext) raises thin -> Optional[Rational]
```

Returning a nonnegative rational `M` asserts both of the following.

- The **same function** has a single-valued analytic extension on an
  open neighborhood of the entire closed rectangle passed to the callback.
- Its complex modulus is at most `M` everywhere on that rectangle,
  including any outward rounding of the argument.

Return `None` when either assertion is uncertain. An enclosure can
contain values on both sides of a branch cut while the chosen branch
fails the analyticity requirement. A finite range alone is insufficient.
The caller supplies the proof, just as the Simpson callback must bound
the true fourth derivative. The solver rejects negative bounds and
propagates callback exceptions.

For exp(z), bounding exp of the rectangle's rightmost real coordinate
suffices. For 16 exp(−16z), use the leftmost real coordinate instead.
For z⁵, the [worker](worker.mojo) uses the fifth power of the sum of
component magnitude bounds. All three functions are entire. The
[tests](checks.mojo) also cover a pole and a square-root branch cut
outside the real integration interval but inside the enlarged rectangle.

## Why the enclosure is valid

Let `m = (a+b)/2` and `h = (b−a)/2` for exact rational endpoints
with `a < b`. Map the standard interval by `x = m + h t`. At Bernstein
parameter `ρ = 4` the ellipse with foci ±1 has semiaxes 17/8 and 15/8.
The real and imaginary radii of the enclosing rectangle are therefore
`17h/8` and `15h/8`, with real center `m` and imaginary center zero.

For order `n` the absolute truncation error is bounded by
**50 h M / 2^(4n)**. This uses the conservative constant for `ρ > 1.1`
in [Johansson, Numerical integration in arbitrary-precision ball arithmetic,
section 2](https://arxiv.org/pdf/1802.07942#page=2). The factor `h`
comes from the change of variables. The design also follows the
[FLINT analytic callback contract](https://flintlib.org/doc/acb_calc/index.html).

1. Try the smallest available order whose truncation bound fits the
   requested radius. The table provides 4, 8, 12, 16, 20, 24 and 28 nodes.
2. Map the enclosed nodes with ball arithmetic and evaluate both members
   of each symmetric pair. Include the uncertainty of the weights in
   the sum, multiply by `h` and add the truncation bound to the radius.
3. Accept only when the **final** enclosure meets the absolute radius
   goal. A good truncation bound can still leave excessive arithmetic error.

The [generator](table.py) uses integers and exact fractions. It brackets
every positive zero of the Legendre polynomial by a sign change. The
degree and symmetry account for all roots. Interval Horner evaluation
bounds the derivative on each bracket. The [Gauss weight formula](https://mathworld.wolfram.com/Legendre-GaussQuadrature.html)
then gives a rigorous interval for each weight. Each node and weight
must fit in one dyadic cell of width 2⁻¹²⁸. The generator also checks
the monomial moments through degree `2n−1` against the emitted cells.
The generated Mojo source lives under `build/gauss/`.

## Work limits and fallback

The real integrand must enclose every value on each input ball.
The normal Simpson assumptions still apply to the fallback. The probe
uses the same `_Work`, `BallContext` and `IntegralResult` as the package.

The certificate costs one evaluation. A successful order-`n` attempt
uses `n + 1` calls. If even the smallest order cannot fit, skip the
certificate. A refused certificate, insufficient order, nonfinite
sample or excessive final radius sends the remaining budget to
`integrate[f, fourth]`. A complete Gauss bound can survive an interrupted
fallback. An incomplete sum cannot serve as an enclosure. When the
last allowed sample fails and no complete bound exists, the whole
interval remains unresolved. Equal endpoints use zero calls.

## Measurements

[Full results](results.csv) cover 46 configurations. All runs used
`[0, 1]` and a shared limit of 65,535 calls. Each row below matches
**achieved absolute bits and working precision**. Times are medians
in microseconds per solve. The ratio divides Simpson time by Gauss
time and includes the analytic callback, table decoding and ball
arithmetic. Table generation and compilation happen before timing.

| Function | Bits | Simpson calls | Gauss calls | Simpson µs | Gauss µs | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| exp(x) | 41 | 252 | 13 | 556.34 | 121.29 | 4.59× |
| | 57 | 2,308 | 17 | 6,711.78 | 175.34 | 38.28× |
| | 73 | 24,364 | 21 | 80,083.44 | 220.69 | 362.87× |
| x⁵ | 20 | 32 | 9 | 34.69 | 81.89 | 0.42× |
| | 36 | 324 | 13 | 418.22 | 119.68 | 3.49× |
| | 52 | 3,372 | 17 | 6,360.05 | 172.10 | 36.96× |
| | 68 | 30,128 | 21 | 64,431.19 | 216.49 | 297.61× |
| 16 exp(−16x) | 26 | 228 | 13 | 546.49 | 123.01 | 4.44× |
| | 42 | 2,112 | 17 | 5,482.07 | 162.72 | 33.69× |
| | 58 | 19,608 | 21 | 71,078.73 | 222.14 | 319.98× |

The comparison also uses common **requested** goals. At 12 bits,
Simpson was faster in all three cases. At 80 bits, the fixed Gauss
orders delivered extra bits. Two Simpson runs exhausted their budgets.
These results answer whether each method could deliver the requested
accuracy under the limit.

| 80-bit goal | Simpson bits | Simpson calls | Gauss bits | Gauss calls | Gauss µs |
|---|---:|---:|---:|---:|---:|
| exp(x) | 80 | 61,648 | 88 | 25 | 264.58 |
| x⁵ | 75 | 65,535 | 84 | 25 | 261.64 |
| 16 exp(−16x) | 66 | 65,535 | 90 | 29 | 319.06 |

The [runner](compare.py) checks the rational bounds against 1/6 or
independent rational enclosures from a factorial series. It uses
the [shared benchmark harness](../measure.py) with shuffled cases,
nine rounds, fresh processes and nominal 20 ms timing samples.
All 414 witnesses passed. The median relative interquartile range
was 2.7%. A fresh build reproduced the table and the accuracy, call
counts and stop reasons for all 46 configurations. All 414 repeat
witnesses passed. The timed worker rejects any Gauss run that used fallback.
The machine ran Linux x86-64 on an Intel Core i9-9980HK, logical
CPU 4, with Mojo 1.3.0 (421b1046).

## Reproduce and extend

From the repository root on Linux, choose an available CPU and run

```sh
bash experiments/certified_calculus/gauss/run.sh 4
```

The script regenerates and checks the tables, runs the seven test
groups at `-O3` and under AddressSanitizer, builds the timing worker
and writes samples and summaries to `build/gauss/`.

These results cover inexpensive certificates for three entire functions.
A single box can be too wide around singularities. The [per-panel
experiment](PANELS.md) measures that case and the cost of repeated
refusals. Both prototypes use the same fixed 128-bit table.
