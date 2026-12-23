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

For the unreserved control in a scratch copy, give the second screen
one additional call by subtracting only the second proof from the
remaining budget and requiring `first + 1` calls before probing.
The summary counts each fallback separately. The raw request file
records achieved bits, precision, calls and stop reason on both paths.
