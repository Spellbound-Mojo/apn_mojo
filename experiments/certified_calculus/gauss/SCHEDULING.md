# Gauss scheduling under a call limit

## Recover a smaller order on the whole interval

The [public solver](../../../src/apn_mojo/calculus/_gauss.mojo) screens
orders on an ellipse with ρ = 4. When the proof succeeded but the next
order was unaffordable, revision `03ddcd7` went directly to real
fallback. For exp on [0, 1] at 112 bits, the first screen needs 32
nodes plus its proof. A budget of 32 missed the goal.

The new path applies only at the root. Reserve one call for a second
proof and one for range fallback. Estimate the error at the largest
remaining order on ρ = 8, provisionally using the first magnitude
bound. If that estimate fits, require a fresh proof for the larger
rectangle and screen its orders using the new bound. Reject an order
that would spend the fallback call. A refused first proof, subdivision
or an already affordable order follows the old path.

The [exp example](../../../docs/examples/integrate_analytic.mojo)
now reaches the goal in 26 calls under the 32-call cap. It spends two
proofs and 24 real evaluations. With a cap of 26 the solver leaves the
extra attempt out. A cap of 27 allows it. At 33 calls the original
candidate fits exactly and the solver uses it. A larger budget can
therefore change both the order and the number of calls.

| Sweep | Requests | Original goals | Spend all on recovery | Leave one range call | New gaps with reserve |
|---|---:|---:|---:|---:|---:|
| Existing grid study | 2,608 | 1,973 | 2,064 | 2,052 | 0 |
| Budgets 4 through 42 | 9,828 | 2,197 | 2,643 | 2,577 | 0 |

Neither variant lost a goal in these sweeps. The [reserved variant](schedule_recovery.csv)
used 557,398 calls on the grid study and 193,737 on the short-budget
study, down from 557,759 and 194,913. An extra probe sometimes displaces
useful real work. In 30 short-budget requests that missed the goal
both times, accuracy fell by one to three whole bits. The grid study
includes repeated controls and overlaps the short-budget study.

A separate [last-node regression](../../../tests/test_gauss.mojo)
distinguishes the alternatives. Integrate the constant one on [0, 1]
at 12 bits with six calls, allowing a point callback to fail near the
right endpoint. Two proofs and four nodes exhaust the budget and leave
a gap in the [unreserved variant](schedule_exact.csv). The adopted
policy skips that probe and certifies the range in two calls. At seven
calls it can try the nodes and still recover the range. The reserve
applies only to newly attempted orders. The [previous comparison](API_REVIEW.md)
found that reserving a call on every order loses existing goals.

## Unequal breakpoints

Revision `1d6c222` gives each panel at depth `d` a provisional fraction
`2^-d` of the absolute radius goal. The initial tree balances the number
of pieces. For cuts at 1/128, 2/128 and 3/128, that assigns a quarter
to each piece even though the last covers 125/128 of the interval.

The new rule gives each **initial** piece the larger of its depth
fraction and its fraction of the total width. For a piece of width
`w` in an interval of width `W`, the screen can multiply its estimate
by `W / (w * 2^d)` when that factor is below one. All comparisons use
exact rationals. The fractions can sum to as much as twice the target.
They influence order selection only. The Gauss remainder still uses
the actual half-width, and the final test still uses the full enclosure.
Adaptive splits revert to depth. Each precision retry seeds the cuts
again with the original width. An order enabled only by the width
adjustment also needs one spare call for range fallback.

With a fourth derivative and an analytic bound, protect four calls per
untouched piece when every remaining piece including the current one
can afford that many. Simpson may need three new point values and a
derivative because Gauss leaves the endpoints unsampled. A shared point
returns a call to the budget. With fewer calls the existing one-call
range reserve applies where possible. Plain real integration is unchanged.

| Sweep | Requests | Goals before | Goals after | Gaps closed | New gaps |
|---|---:|---:|---:|---:|---:|
| One unequal cut | 11,520 | 3,208 | 3,208 | 0 | 0 |
| Midpoint control | 1,920 | 532 | 532 | 0 | 0 |
| Four or eight pieces | 4,800 | 1,194 | 1,232 | 5 | 0 |
| Every budget from 6 through 85 | 25,600 | 3,713 | 3,861 | 10 | 0 |

No previously met goal was lost in these sweeps. The last two overlap.
All 12,436 requests without cuts produced identical output to `1d6c222`.
In the dense sweep, calls fell from 1,073,667 to 1,070,067. Of the
requests that met the goal both times, 864 had up to eight fewer bits
of extra accuracy. Among those that exhausted the budget with an
enclosure both times, 238 lost one to four bits. These are counts of
callbacks and outcomes. They do not establish a wall-time improvement.

The [policy comparison](width_summary.csv) explains the choice.

- Using only width throughout the tree (`width`) made tiny pieces more
  expensive. It lost 27 goals and eight enclosures on the unequal
  two-piece sweep.
- Using the larger fraction throughout (`larger`) and protecting
  Simpson alone (`reserve`) each lost one goal on the multi-cut sweep.
- Combining them throughout (`larger_reserve`) gained 181 goals on
  the dense sweep but lost 14 enclosures near a pole. For example,
  integrating 1/x² from 1/256 to 1 with a cut at 1/128, a 16-bit goal
  and 70 calls previously returned a coarse bound containing 255.
  Changing the orders of later splits left a gap.
- Restricting the width adjustment to the initial pieces
  (`initial_only`) kept those enclosures. A separate [last-node
  regression](../../../tests/test_gauss.mojo) still found a gap with 20
  calls. Integrate one at ten bits on the four pieces above, with a
  callback that returns an indeterminate ball near the right endpoint.
  The last node exhausted the budget before range fallback.
- Requiring one spare call for orders enabled by width (`initial_reserve`)
  recovered that case in 17 calls. This cost 17 of the 165 potential
  gains on the dense sweep. At eight bits, exp on the same four pieces
  uses 20 calls under a cap of 21 with range fallback. With only the
  first cut, Simpson can finish in seven calls under a cap of eight.

## Runtime at matched accuracy

The [timing study](schedule_times.csv) compares `03ddcd7` with `b64c438`
on a Linux x86-64 Core i9-9980HK using Mojo 1.3.0. Both builds must meet
the requested absolute radius for every timed pair. Extra accuracy can
differ. The first 26 pairs also use identical call limits. In the final
three, the baseline gets a higher limit so both builds finish.

| Integrand and fallback | Bits | Cap before / after | Median µs before / after |
|---|---:|---:|---:|
| exp, range, cuts at 1, 2 and 3 over 128 | 8 | 25 / 25 | 225 / 180 |
| scaled exp, range, same cuts | 8 | 512 / 512 | 4,308 / 2,476 |
| loose exp bound, Simpson, cuts at 125, 126 and 127 over 128 | 8 | 41 / 41 | 397 / 39 |
| loose exp bound, Simpson, whole interval | 8 | 27 / 27 | 10 / 439 |
| loose exp bound, Simpson, whole interval | 16 | 33 / 33 | 29 / 441 |
| exp, Simpson, whole interval | 112 | 33 / 32 | 405 / 314 |

The controls without cuts moved by about 1–2%. Several unequal
partitions got substantially faster. The largest regression came from
recovering an expensive order when the first analytic proof was very
loose. The `loose` and `marginal` callbacks deliberately multiply a
valid exp bound by 2^110 and 2^139 respectively. At eight bits and
27 calls the solver replaced one Simpson panel with two proofs and
24 Gauss nodes. At 24 bits and 33 calls, it reduced the call count
from 33 to 26 but took five times as long. The dyadic Simpson arguments
and narrow Gauss node balls cost different amounts to evaluate.

The [driver](schedule_time.py) pins the workers to one logical CPU,
warms it for two seconds, then shuffles both builds and all inputs
in each of 21 rounds. Each worker warms the method, times a pilot,
then targets 20 ms of repeated solves. The timer excludes process
startup, construction of the cuts and validation of exact endpoints.
The driver checks every sample against independent rational bounds
and requires a stable witness for each build. Times are separate
medians. Ratios are quartiles of the within-round new/old times.
These cases probe specific changes and controls. Their frequencies
do not represent an application workload.

## Let a recovered order compete with Simpson

The [follow-up timings](simpson_times.csv) repeat the same comparisons
against `03ddcd7` after the derivative check. At 16 bits and 33 calls
with the loose bound, the median fell from 441 µs in the first run
to 28 µs. The baseline measured 29 and 30 µs respectively. All six
regressions in the loose-bound group now beat their baseline times.
The tightest budgets still have a tradeoff.

This check applies only when a second proof made a whole-interval
order affordable, the caller supplied a fourth derivative and the order
has at least as many nodes as the requested bits. The last condition
is a cost heuristic
for identifying an expensive order at modest accuracy.

The first implementation required room for a separate range evaluation
after the derivative and all the nodes. The solver estimates how many
Simpson panels fit at four calls each, counting the derivative already
evaluated. With width `w`, fourth derivative magnitude `M` and `p`
panels, compare
`w^5 M / (2880 p^5)` with the radius goal. The projected decay assumes
that subdivision also tightens the derivative enclosure. It only decides
which work to try. Each panel still carries its own certified remainder.

When the estimate fits, reuse the derivative to bound the first Simpson
panel, then spend the projected splits on real refinement. A steep
polynomial such as x^48 can have a large fourth derivative even though
its range lies in [0, 1]. The [public tests](../../../tests/test_gauss.mojo)
check that this case keeps the Gauss order and that failure at a Simpson
endpoint can still fall back to the range.

The [original sweeps](schedule_simpson.csv) retained all 2,052 grid
goals and 2,577 short-budget goals from `b64c438`. A denser check of
9,048 requests across four workloads, budgets 4 through 42 and goals
4 through 32 kept all 4,191 goals. Calls fell from 160,734 to 155,500.
At a 27-call cap, the 24-node order plus two proofs left exactly
one call. This version kept that call for the range. At 28 calls, the
same eight-bit request took six calls including both proofs.

## Reuse an identical interval callback

For exp, sin and cos, the fourth derivative is the function itself.
When the caller supplies the same callback in both positions, the solver
can spend its last spare call on the derivative. The result also bounds
the integrand on exactly the same argument ball at the same precision.
The solver checks callback identity through the specialized real rule
at compile time. Two distinct callbacks still need separate allowances,
even if their outputs happen to agree.

The saved image belongs to this panel alone. If Simpson looks affordable,
the solver uses the value as the derivative enclosure. If the estimate
fails and the Gauss nodes can use the entire remaining budget, the solver
keeps the image until the last node succeeds. On failure, the ordinary
range rule scales it by the panel width without another callback.
The [regression tests](../../../tests/test_gauss.mojo) force a final-node
failure on [0, 2] and compare both endpoints with a direct range solve.
They also cover a failed Simpson endpoint and an indeterminate interval
evaluation followed by successful Gauss nodes.

The [comparison with `b6a2740`](shared_summary.csv) retained all previous
goals and complete enclosures. All 2,608 grid and 15,264 coverage
requests produced identical witnesses. In the 9,048-request derivative
sweep, 40 requests used fewer calls, 12 used one extra call and 41
had fewer bits of spare accuracy. Total calls fell from 155,500 to
154,832. The short-budget sweep overlaps the derivative sweep.

The [paired timings](shared_times.csv) compare the same two builds
over 21 rounds on Linux CPU 2. All 1,218 timed samples passed the
certificate checks. With the loose exp bound and a 27-call budget,
both builds met each requested goal. The faster path spends less
time computing extra bits. At eight requested bits the old result
had 27 bits and the new one has 11.

| Requested bits | Calls before / after | Median µs before / after |
|---:|---:|---:|
| 8 | 26 / 6 | 452.1 / 16.1 |
| 12 | 26 / 10 | 450.8 / 26.5 |
| 16 | 26 / 10 | 452.7 / 26.7 |
| 20 | 26 / 18 | 452.8 / 46.7 |

A [separate run against the original solver](shared_original_times.csv)
used `03ddcd7` as the baseline. Both builds achieved the same number of
bits on each of these four inputs. At eight bits the original solver
went straight to Simpson after the first proof and took 10.5 µs in
five calls. The current solver also tries the second proof and takes
16.1 µs in six calls. At 12, 16 and 20 bits the current solver used
one or two fewer calls and ran 6–10% faster.

## Reproduction

The [worker](schedule.mojo) runs the public API with both fallbacks.
The [driver](schedule.py) validates the exact endpoints against independent
rational references, checks the radius goal, call cap and gap coordinates,
then compares results in request order. The short sweep includes a prover
that refuses the larger box, a full complex exponential proof, scaling,
an inflated bound, a pole and a branch cut.

On Linux, run from a repository containing the baseline commit. Use a
fresh directory for the two binaries. Only the package under test varies.

```sh
common=experiments/certified_calculus
here="$common/gauss"
out=$(mktemp -d)
git archive 03ddcd7 src | tar -xf - -C "$out"
python3 "$here/table.py" "$out/_gauss_table.mojo" --max-order 40 --wide-bits 192 --wide-bits 256
for variant in before after; do
    include=src
    if [ "$variant" = before ]; then include="$out/src"; fi
    pixi run --locked mojo build -j3 -O3 --Werror --fp-mode=contract=off \
        -I "$include" -I "$common" -I "$here" -I "$out" \
        "$here/schedule.mojo" -o "$out/$variant"
done
PYTHONPATH="$common" python3 "$here/schedule.py" "$out/before" "$out/after" "$out/results"
```

To reproduce the first runtime comparison, use the same worker from
the checkout for both builds. Compile the second against a separate
archive of `b64c438` if the current package has changed. On Linux run
the following with an available logical CPU.

```sh
PYTHONPATH="$common" python3 "$here/schedule_time.py" "$out/before" "$out/after" "$out/times" --cpu 2
```

For the shared callback comparison, use `b6a2740` as the baseline in
the build above. Run the timing driver and run `schedule.py` once per
group with separate output directories. The default produces the grid
and short-budget groups. Use `--derivatives` and `--coverage` for the
other two. Repeat the timings with the `03ddcd7` baseline for the
original solver comparison.

For the unreserved control in a scratch copy, give the second screen
one additional call by subtracting only the second proof from the
remaining budget and requiring `first + 1` calls before probing.
The summary counts each fallback separately. The raw request file
records achieved bits, precision, calls and stop reason on both paths.

For the derivative check, use the `b64c438` package as the baseline
for `schedule.py`. Run it both with the default inputs and with
`--derivatives`. For the timing comparison keep the original `03ddcd7`
baseline, so the ratios in both timing tables have the same denominator.

For the breakpoint comparison, repeat the build in a fresh directory
with `1d6c222` as the baseline. Run the default comparison as a control
and then run each of the three additional sweeps.

```sh
for sweep in cuts meshes dense; do
    PYTHONPATH="$common" python3 "$here/schedule.py" "$out/before" "$out/after" \
        "$out/$sweep" "--$sweep"
done
```

The `cuts` sweep includes midpoint controls. The other sweeps include
clusters at either end and geometrically spaced cuts. To reproduce the
alternative policies, pass the discount unconditionally to `_fits` in
`_screen` to remove the spare-call check. Return one from `initial_reserve`
to disable the Simpson reserve. Omit the width assignment for the depth control.
For a width adjustment throughout the tree, keep the width when seeding
finishes. For pure width, compare only the scaled estimate and allow
the factor to exceed one. Keep the unscaled error in the returned order
in every variant.
