# Adaptive Gauss–Legendre integration

**Keep certification opt-in.** For a nearby pole, per-panel certification
was about 13× faster than Simpson at 39 achieved bits. It also reached
80-bit goals that Simpson missed near the pole and a square-root
branch cut. At 12-bit goals Simpson won all six comparisons.
[Full measurements](panels.csv) include callback costs.

## One solver, two panel rules

The package's [integration tree](../../../src/apn_mojo/calculus/integration.mojo)
takes a private, statically selected panel rule. Its real rule still
tries Simpson when a fourth derivative is available, then falls back to
a range enclosure. The [experimental rule](rule.mojo) first tries
the [single-panel analytic certificate](README.md#what-a-caller-must-prove)
on the current box. A refusal, an unavailable order or an invalid node
hands the remaining calls to that same real rule. Exceptions propagate.
All rules charge one shared budget, including failed probes.

A panel at depth `d` gets a truncation allowance of `2^(-goal-d)`.
Each split divides that allowance equally. Node and weight uncertainty,
rounding, and the analytic remainder all contribute to the actual
radius. A finite result can still need refinement. Only the complete
root enclosure can satisfy the goal. The tree retains any tighter
parent bound during an interrupted split and discards point samples
on a precision retry.

The [worker](panels.mojo) compares four strategies.

| CSV method | Analytic probes |
|---|---|
| `simpson` | None |
| `single` | One on the original interval, then the real solver |
| `eager` | Every panel with enough remaining calls |
| `adaptive` | Start with every panel. After three consecutive failures, skip 1, 3, 7, … panels between attempts. Reset after a finite Gauss result or a precision increase. |

The retry counter spans the solve at one working precision, including
siblings. It changes which rule is tried. It never establishes an
analyticity claim for another box. The public overloads use only the
real rule. The package has no dependency on the generated table.

## Near a pole and a branch cut

Both [integrands](cases.mojo) are smooth on `[1/256, 1]`. The real
projection of the initial complex box extends through zero. The
certificate requires a strictly positive real lower bound, which
excludes both the pole of `1/x²` and the cut of the principal square
root. Smaller boxes can meet this requirement. Simpson bounds the
other panels when possible.

For `1/z²`, the reciprocal square of the real lower bound encloses
the maximum modulus from above. For the square root, if
`u = max |Re z| + max |Im z|`, then `|√z| ≤ √u ≤ 1 + u`. The
[checker](../measure.py) verifies that the final enclosures contain
the exact integrals 255 and 1365/2048 respectively.

Times below are median microseconds per solve. At 23 and 39 bits
both methods achieved the same accuracy at the same working precision.
The square-root rows compare the cost of satisfying a common request.
On both functions the single-panel strategy spent one call on the
initial refusal before Simpson took over.

| Function | Goal | Bits, Simpson / adaptive | Calls, Simpson / adaptive | Simpson µs | Adaptive µs |
|---|---:|---:|---:|---:|---:|
| 1/x² | 12 | 12 / 17 | 299 / 109 | 435.84 | 771.37 |
| 1/x² | 23 | 23 / 23 | 1,091 / 137 | 1,950.07 | 1,085.38 |
| 1/x² | 39 | 39 / 39 | 9,431 / 173 | 18,879.53 | 1,454.25 |
| √x | 24 | 24 / 26 | 153 / 105 | 217.59 | 747.97 |
| √x | 40 | 40 / 42 | 1,005 / 141 | 1,862.69 | 1,104.81 |
| √x | 56 | 56 / 58 | 8,889 / 177 | 25,813.84 | 1,604.98 |

At an **80-bit goal**, Simpson and the single-probe strategy both
exhausted 65,535 calls. Both per-panel strategies met the goal.

| Function | Simpson bits | Single bits | Adaptive bits | Adaptive calls |
|---|---:|---:|---:|---:|
| 1/x² | 53 | 53 | 83 | 269 |
| √x | 70 | 70 | 90 | 249 |

## Cost of a certificate

All four controls integrate exp on `[0, 1]`. The `exp` certificate
bounds the rightmost real coordinate using one real exponential.
The `complex` variant evaluates the complex exponential on the box
and bounds its modulus. Both certify the initial panel.

Two more controls exercise refusals. The `refused` callback computes
the complex bound but only accepts it if it is at most one. No panel
of positive width qualifies. The `delayed` callback first requires
an imaginary upper endpoint of at most 1/4. It can certify the first
grandchildren. Skipping one of those panels costs an additional split
when the real rule leaves that panel too wide.

| Certificate | Goal | Eager calls | Adaptive calls | Simpson µs | Eager µs | Adaptive µs |
|---|---:|---:|---:|---:|---:|---:|
| Complex | 40 | 13 | 13 | 536.27 | 142.82 | 132.61 |
| Complex | 56 | 17 | 17 | 5,870.16 | 186.48 | 187.06 |
| Refused | 40 | 365 | 252 | 525.60 | 1,543.84 | 599.50 |
| Refused | 56 | 3,023 | 2,027 | 5,935.14 | 15,673.15 | 6,004.43 |
| Delayed | 40 | 63 | 78 | 542.42 | 542.33 | 695.19 |
| Delayed | 56 | 79 | 98 | 5,975.95 | 771.70 | 985.55 |

At 40 bits, backoff reduced the extra calls for repeated refusal
from 121 to 8. The delayed case took 28% longer with backoff than
with eager retries. The two policies achieved 42 bits there. A
refusal gives no indication of whether subdivision will help.

## Reproduce and interpret

Run from the repository root on Linux, substituting a free logical CPU.

```sh
bash experiments/certified_calculus/gauss/run.sh 4 panels
```

The runner regenerates the tables, runs the [panel tests](panel_checks.mojo)
at `-O3` and under AddressSanitizer, and writes raw samples and a summary
to `build/gauss/adaptive/`. The [comparison](compare.py) uses the
[shared harness](../measure.py) with fresh processes, shuffled order,
nine rounds and a nominal 20 ms timing sample. Exponential witnesses
must enclose an independent rational interval for e − 1. The checker
also verifies every radius, budget and reported stopping reason.

Three runs on an Intel Core i9-9980HK, CPU 4, Linux x86-64, Mojo 1.3.0
(421b1046) verified 2,376 witnesses. All 88 configurations reproduced
the same achieved bits, call counts, working precisions and stop
reasons. The first run overlapped a package build. In two subsequent
runs without compilation the 39-bit pole speedup was 12.95–12.98×.
At 56 bits with the full complex exponential it was 30.39–31.38×.
The median relative interquartile ranges of the two runs were 10.3%
and 3.4%. The tables and CSV report the last run.

The ordinary solver produced byte-identical [stress traces](../stress.mojo)
for 778 solves before and after introducing the panel rule. The
experiment still uses a fixed table of orders up to 28 and 128-bit
node and weight enclosures. The [range fallback comparison](FALLBACK.md)
tests integration without a fourth derivative and isolates the
limits of the available orders and stored precision.
