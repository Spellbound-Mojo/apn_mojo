# Subdivision before the first complete enclosure

The aim is to return a complete bound more often under a fixed evaluation
limit. For example, integrate 1/x² on [1/256, 1] to 16 bits with the
analytic proof and range fallback. With 40 calls, revision `e9a051e`
left a gap near the left endpoint. The [updated solver](../../../src/apn_mojo/calculus/integration.mojo)
returns a coarse enclosure containing 255. It still reports the
evaluation limit. A complete enclosure and a met accuracy goal are
separate outcomes.

## Where to reserve calls

The tree already splits missing pieces before improving finite bounds.
Within a split, an expensive rule on one child can exhaust the budget
before the other child gets a bound. A wide interval near a pole may
need several more splits to become finite.

For the analytic solver only, while the solve has no complete bound,
leave one call for the right child if possible. If the left child
remains unresolved, also limit the right child's spending. At child
depth `d`, keep up to `2d` calls for future work, leaving the right
child at least one available call. This estimates another path as
deep as the current one at two range evaluations per split. The
[Gauss rule](../../../src/apn_mojo/calculus/_gauss.mojo) supplies the
estimate. The tree uses the same temporary cap as for initial cuts.
Unused calls return to the shared budget immediately.

A finite left child releases the extra reserve. A complete enclosure
from any precision turns the policy off. The derivative and range
overloads without an analytic proof retain their previous schedules.

## Results

The [comparison](coverage.csv) checks revision `e9a051e` and each
candidate with the same [worker](schedule.mojo). The main sweep covers
1/x² and sqrt(x) on [1/256, 1], plus 1/(257/256 − x)² to move the
pole to the opposite side. Both inverse-square integrals equal 255.
The square-root integral is 1365/2048. The [driver](schedule.py)
checks rational containment, goal status, gap coordinates and budget
for both builds. Each request tests one of two real fallbacks.

| Main sweep | Requests | Gaps before | Gaps after | Goals on both |
|---|---:|---:|---:|---:|
| Left pole | 5,088 | 3,325 | 2,507 | 432 |
| Right pole | 5,088 | 4,150 | 4,025 | 301 |
| Branch cut | 5,088 | 32 | 32 | 1,159 |
| Total | 15,264 | 7,507 | 6,564 | 1,892 |

The adopted policy closed 943 gaps. No previous enclosure was lost.
All previously successful requests produced identical witnesses. Among
requests that exhausted the budget with a bound on both builds, 13
lost one or two bits of accuracy and 347 improved. Both builds spent
889,103 calls. Moving the pole changes the traversal order and the
cost of evaluating the reflected function. The gains on the right
were smaller.

A second sweep took every even budget from 80 through 180 for 8 and
16 bits and through 340 for 40 and 80 bits, with zero or one cut.
Across 4,368 requests, gaps fell from 648 to 338 and all 2,256 goals
were retained. The [earlier dense sweep](SCHEDULING.md#unequal-breakpoints)
closed 871 gaps and retained 3,861 goals. These sweeps overlap.

The [timing comparison for this pass](coverage_times.csv) uses the
[matched-accuracy protocol](SCHEDULING.md#runtime-at-matched-accuracy)
with the original `03ddcd7` baseline. The six whole-interval controls
had median paired time ratios within 1% of one. The 16-bit case with a
loose exp bound took 26 µs at a cap of 33. At a cap of 27 only the
range fallback fit after the recovered Gauss order. The eight-bit
case took 426 µs against 10 µs on the baseline. The
[next pass](SCHEDULING.md#reuse-an-identical-interval-callback)
uses the same interval evaluation for both the derivative and fallback.

## Alternatives

The first five policies used only the left pole and the branch cut.
These are the `left_and_cut` rows in the CSV. Each policy applies while
the integral has no complete bound.

| Policy | Change | New complete bounds | Lost goals |
|---|---|---:|---:|
| `ranges` | Limit both children to one call each | 2,037 | 174 |
| `right_range` | Reserve one for the right, limit it to one if the left fails | 1,790 | 154 |
| `sibling` | Only reserve one for the right | 71 | 0 |
| `one_split` | Also reserve two for another split if the left fails | 293 | 0 |
| `depth` | Reserve two per level instead of two in total | 818 | 0 |

The `both` variant withheld the depth reserve from the left child too,
before either child had been evaluated. It closed more gaps overall
but lost 35 goals and ten existing enclosures on the main sweep.
The [regression tests](../../../tests/test_gauss.mojo) include a
97-call goal that distinguishes the policies.

## Reproduce

Follow the [two-build procedure](SCHEDULING.md#reproduction) using
`e9a051e` for the baseline and the current worker for both builds.
Run the following on Linux with Mojo 1.3.0.

```sh
for sweep in coverage frontier dense; do
    PYTHONPATH="$common" python3 "$here/schedule.py" "$out/before" "$out/after" \
        "$out/$sweep" "--$sweep"
done
```

For the first five policies, omit the reflected case from `coverage()`
and change the two child allowances as in the table. For `both`, give
the left child a reserve of `2d + 1` while keeping the right allowance
unchanged. Compare lost enclosures independently from the change in
the total number of gaps.
