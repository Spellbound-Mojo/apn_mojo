# Adding certified Gauss panels to the public integrator

Architecture review of `280333a` on Mojo 1.3.0, 23 December 2026.

**Implementation update.** Both proposed overloads are now available.
The [probe](review.mojo) calls the public package directly. The findings
below describe the pre-promotion revision. See the [current reference](../../../docs/content/reference/calculus.md#supply-an-analytic-bound)
for the callback contract.

The public overloads matched the unmonitored prototype on all 2,608
requests from the grid study on Linux x86-64. The comparison checked
the exact enclosure or gap endpoints, stop, calls and working precision
against the pre-promotion worker. There were 1,973 successful goals,
608 wider complete bounds and 27 gaps in 557,759 calls. The
[public Gauss tests](../../../tests/test_gauss.mojo) cover both fallback
forms, negative bounds, exceptions, retries with cuts, last-node
failure, unequal cuts and a square-root branch point. Both Linux x86-64
and macOS ARM64 passed optimized and AddressSanitizer builds on Mojo
1.3.0. The [analytic example](../../../docs/examples/integrate_analytic.mojo)
also ran against a precompiled package on each platform.

**Keep one `calculus.integrate` entry point.** Add a named compile-time
callback when the caller can certify an analytic continuation. Keep the
existing real rules as the fallback. First fix precision retries with
breakpoints and the signature parser. This review leaves the public
package unchanged.

## What the caller would write

| Proposed call | First choice | Real fallback |
|---|---|---|
| `integrate[f]` | Range | — |
| `integrate[f, fourth]` | Simpson | Range |
| `integrate[f, analytic_bound=proof]` | Certified Gauss | Range |
| `integrate[f, fourth, analytic_bound=proof]` | Certified Gauss | Simpson, then range |

All four forms take the same endpoints, `abs_bits`, `max_evaluations`,
`context` and `breakpoints`. All return `IntegralResult`. The named
parameter distinguishes the new proof from a real fourth derivative.
The two existing forms require no complex callback.

The [dispatch probe](review.mojo) compiled all four forms. A second
build put both new overloads directly in a disposable copy of
[integration.mojo](../../../src/apn_mojo/calculus/integration.mojo).
Mojo accepted a required keyword-only compile-time parameter after
`*` and a function-local import of the private Gauss rule. Adding
overloads in another module after importing `integrate` failed with
an invalid redefinition. Keep the overload set together.

Using only that copy's `src` include path, a client integrating the
constant one with a successful proof took 1, 4, 5 and 5 calls in the
order above. The [26 existing integration tests](../../../tests/test_integration.mojo)
also passed at `-O3`. Both real-only test binaries occupied 2,561,000
bytes on disk. GNU `size` reported 336 additional bytes of text for
the prototype. This measures one consumer on Linux x86-64. Package
build cost and macOS code size remain open.

The callback follows the [existing analytic contract](README.md#what-a-caller-must-prove).

```mojo
def proof(z: ComplexBall, /, *, context: BallContext) raises -> Optional[Rational]:
    ...
```

Returning a nonnegative M asserts that the same real function extends
analytically to a neighborhood of the **entire closed rectangle** and
has modulus at most M throughout it. A finite complex evaluation alone
cannot establish analyticity. Return `None` on uncertainty, including a
possible pole or branch cut. A negative M is an error. Propagate raised
exceptions. Each larger rectangle needs its own proof. Even at an exact
breakpoint, a rectangle can extend across a kink. A real fallback must
still satisfy its own [callback contract](../../../docs/content/reference/calculus.md).

## Findings before promotion

### 1. Reset the rule when rebuilding a tree

The [rule](rule.mojo) resets probe spacing, progress and pending previews
in `area` at depth zero. The [tree](../../../src/apn_mojo/calculus/integration.mojo)
evaluates only leaves when it starts from cuts. The root is then a sum,
so a retry at higher precision can inherit a decision to skip a proof.
The preview cache also lacks a precision key.

The `retry` case uses one cut at 1/2, a deliberately broad range for the
constant one, and a prover that starts working at 16 bits. Starting at
8 bits with a 10-bit goal, the current rule needed **32 calls**. An
isolated variant resetting on a change of `work.bits` needed **20**.
At a cap of 20 the current rule returned a valid but too-wide bound.

Have `_refine` call a default no-op `begin_precision` hook immediately
before each `_partition`, including the first. Reset refusal history,
progress and cached previews there. Separate per-attempt decisions
from cumulative statistics. Preserve the one work budget, the best
complete enclosure and the monotonically increasing table width.
Test with zero, one and several unequal cuts.

### 2. Preserve exact-fit orders and document the coverage tradeoff

A certificate and four nodes can exactly exhaust a panel allowance.
If the final node returns an indeterminate ball, the panel cannot
afford its range fallback. The `node` case deliberately refuses that
last node on the first half of [0, 1]. Both whole halves have easy
range bounds.

| Total call limit | Current outcome | Reason |
|---:|---|---|
| 5 | Goal met in 2 | Both pieces use their ranges. |
| 6 | Gap after 6 | The first half spends five calls and the second spends one. |
| 7 | Goal met in 7 | The first half can also afford its range fallback. |

The opposite case, `fit`, has weak ranges and good nodes. Keeping an
extra call in reserve loses the goal at five calls. Neither schedule
guarantees coverage or success on arbitrary callbacks. An unresolved
panel correctly reports missing evidence. Never interpret it as zero.

I compared a blanket one-call reserve with allowing every order that
fits. The [changed cases](review_decisions.csv) cover both real fallbacks.
The sweep contains 2,608 requests including 70 repeated controls.

| Policy | Goals met | Gaps | Total calls |
|---|---:|---:|---:|
| [Previous monitored run](PROMOTION.md) | 1,973 | 27 | 513,351 |
| No early stop, allow exact fits | 1,973 | 27 | 557,759 |
| No early stop, reserve one call | 1,959 | 22 | 557,759 |

Among **2,538 distinct requests**, reserving a call closed five gaps
but lost 12 goals. For exp at 153 bits with 41 calls, the exact-fit
rule achieved 156 bits. The reserve left 26 bits with Simpson and four
with range fallback. Keep exact fits by default. Continue reserving
one range call per remaining initial piece where possible. A possible
mapped exception replay has a separate, mandatory budget check.

### 3. Keep stopping semantics honest

Disabling the [plateau monitor](PLATEAU.md) changed 16 early stops into
budget stops, costing 44,408 additional calls. The same requests met
their goals and the same gaps remained. The monitor can stop with both
precision and calls left. The existing public stop reasons cannot
describe that outcome. Start with monitoring disabled and leave
`_refine`'s experimental early return private. Revisit an explicit
stagnation status only if users want to opt into that tradeoff.

### 4. Fix the docs parser before exporting the overloads

[parse_signature](../../../scripts/api_docs.py) skips a bare `*` in
runtime arguments but currently turns the same separator in square
brackets into an unnamed variadic parameter. Reproduced with the
proposed declaration. Test both forms, retain the separator in the
displayed signature and exclude it from the parameter list.
Regenerate the export inventory and API docs together.

## Boundaries inside the package

- **Tree and work.** Keep `_integrate`, `_refine`, `_Samples` and
  [`_Work`](../../../src/apn_mojo/calculus/_evaluation.mojo) as the only
  owners of refinement, sample lifetime, retries and accounting.
  Count refused proofs, node evaluations and derivatives. Move the
  shared exact comparison `_narrow_enough` out of the root solver.
  Exclude the single-panel `attempt` path that edits fallback results.
- **Gauss rule.** Use one private rule parameterized by the real
  fallback. Start with [guarded selection](POLICIES.md), [delayed
  grid promotion](PROMOTION.md) and [retention](RETENTION.md). Remove
  comparison-only switches and counters from the shipping rule.
  Keep order screening separate from the proven remainder. A local
  fit guides spending. Only the whole enclosure can satisfy the goal.
  For unequal cuts, compare the current depth allowance with a
  width-proportional allowance before switching. Depth describes the
  balanced tree and can give a tiny piece half the budget for error.
- **Tables.** Generate a private module from [table.py](table.py) for
  orders 4 through 40 in steps of four at 128, 192 and 256 bits.
  Verify regeneration and moments in CI. Consumers should need only
  the Mojo package. Let real refinement continue above the table limit.
- **Execution.** Start with scalar nodes. Keep [mapping](NODES.md)
  opt-in and experimental until thread safety, failure replay and
  nonfinite-node costs have a documented contract. Preserve the
  existing `vmap` executor and summation order.
- **Geometry.** Keep [learned partitions](../PARTITIONS.md) explicit.
  Reuse exact cuts through `breakpoints` and recompute every bound.
  The result need not retain a tree. Keep [endpoint substitutions](../substitution.mojo)
  as caller-provided transformations with independent proof obligations.

## Validation and reproduction

Run the [probe](review.mojo) from the repository root on Linux.

```sh
bash experiments/certified_calculus/gauss/run.sh 4 review
```

This generates certified tables, checks dispatch and reports the three
budget cases in optimized and AddressSanitizer builds. Both passed on
Linux x86-64. It asserts the mathematical result and call limit without
locking the current scheduling failures into the test suite.

For the larger comparison, use the [promotion run](PROMOTION.md) as
the monitored control at revision `280333a`. In separate scratch copies
of [limits.mojo](limits.mojo), pass `False` for the last argument of
both `_trial` calls and set the rules' patience to zero. Keep retention,
guarded selection and delayed grids enabled. In the reserve variant,
add `work.available(order.value().n + 1)` to the fitting-order branch
in `_Adaptive.area`. The successful retry prototype reset the three
fields on a precision change. The sweep uses no cuts, so both reset
conditions coincide there.

Build each worker against the same three grids. For each tuple from
[grid_requests](policies.py), run [inspect](limits.py) with the tuple's
budget, `selection="deferred"` and `patience=2`. These CLI arguments
select the same retained policy in the worker. The scratch builds
disable monitoring internally. Compare stops, bits, calls and proofs
in request order. The CSV includes every row where the monitor changed
the stop or the extra reserve changed recorded outcomes or counts.
The two fallback names are `adaptive` for Simpson and `gauss_range`
for ranges. A distinct request is a unique combination of integrand,
fallback, bit goal and call budget.

## Original promotion plan

Fix the retry lifecycle and add permanent seeded regressions first.
Then fix the signature parser and prototype the two named overloads
in the package. Before promotion, run the public integration and Gauss
tests, check generated tables and docs, and compare existing real-only
consumers on Linux x86-64 and macOS ARM64.
