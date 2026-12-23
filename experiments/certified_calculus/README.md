# Certified real integration and root finding

**Implementation status, 2026-12-23.** The [shared evaluator](../../src/apn_mojo/calculus/_evaluation.mojo)
supports both [bracketed roots](../../src/apn_mojo/calculus/roots.mojo)
and [adaptive integration](../../src/apn_mojo/calculus/integration.mojo).
[The probe](probe.mojo) calls both public solvers in `apn_mojo.calculus`.
The [matched-accuracy benchmarks](BENCHMARKS.md) compare runtime, calls
and memory for bisection, opt-in interval Newton and both integration rules.
The [Gauss API review](gauss/API_REVIEW.md) describes the optional
analytic bound now supported by both real rules. See the
[public example](../../docs/examples/integrate_analytic.mojo).

## Shared contract

A result answers two separate questions. What has been proved? Did the
calculation reach the requested accuracy? Keep the proof even if a limit
prevents further refinement.

- Accept ordered, finite exact endpoints. Use `Rational` for coordinates,
  widths and subdivision, with exact conversion from `Integer`. Introduce
  `Float` endpoints only with a checked conversion policy for extreme
  exponents. A compact floating-point value can have a huge denominator.
- Specialize on a pure callback with the Mojo 1.3 signature below.
  It must enclose the values of the same real function at **every**
  point of its argument. It must report an enclosure failure if it cannot
  meet that contract. Derivative callbacks have the same obligation.
  The caller supplies the mathematical hypotheses of the chosen method.
  No amount of sampling can verify an arbitrary callback's honesty or
  establish continuity.
- Reuse [`BallContext`](../../src/apn_mojo/ball/context.mojo) for the
  precision requested of a callback. Require a positive `max_evaluations`
  and an absolute accuracy goal in bits. Keep solver work limits separate
  from the numeric context. Record actual callback counts, including
  guards, derivatives, retries and unsuccessful probes, plus the largest
  precision requested. A cached evaluation costs no further calls.
- Only accept finite evidence. An indeterminate ball can contain every
  number, including zero. A nonfinite enclosure gives no sign or range
  proof. A user exception, an invalid argument or a checked storage
  failure propagates as an error. Do not classify exceptions by parsing
  messages.
- Return enclosures. A caller who needs one rounded `Float` can use
  [`ball.to_float_if_certain`](../../src/apn_mojo/ball/sets.mojo).
  A radius goal alone does not guarantee unique rounding or trap status.

```mojo
comptime Evaluator = def(Ball, /, *, context: BallContext) raises thin -> Ball
```

The probe compiled this signature with user functions and a one-line
adapter for `ball.exp`. No automatic differentiation or new dependency
is required.

### Why exact endpoints matter

APN stores a [30-bit radius](../../src/apn_mojo/ball/_radius.mojo).
`Ball.from_interval(0, Rational(1, 3))` reached about `-7.76e-11` at the
lower end with 64, 128 and 256 midpoint bits. `ball.sqrt` correctly
reported an indeterminate result on that enlarged domain. Increasing midpoint
precision alone did not repair the domain.

Construct a fresh enclosing ball from the exact endpoints of each
subinterval. Use those endpoints for lengths, shared sample keys and
proofs of coverage. [`ball.split`](../../src/apn_mojo/ball/sets.mojo)
splits the ball it receives, including any extra width. Summing the
integrals over those enlarged halves can change the answer. If a rounded
argument reaches outside the callback's domain, try subdivision or a
tighter valid enclosure. Otherwise report an unresolved domain. Do not
silently clip the argument or infer that the original function has a pole.
[FLINT's real root algorithms](https://flintlib.org/doc/arb_calc/index.html)
also separate exact interval endpoints from ball evaluation.

### Precision and work

Share one small evaluator that counts calls, constructs point or interval
arguments and passes the context. Give each solver its own stopping test
and refinement policy. The existing [certification driver](../../src/apn_mojo/ball/_certified.mojo)
aims at one correctly rounded scalar. Calculus also needs spatial
subdivision and a way to return a partial proof.

For a nonnegative goal of `b` bits, start with the following policy.

1. Use the explicit context precision or start at `max(32, b + 16)`.
   Respect an explicit `max_precision`, clamping an implicit start and
   rejecting an explicit start above it. Default to the existing scalar
   budget convention `max(8p, p + 4096)` for starting precision `p`.
   Check integer growth. These are scheduling choices, independent of
   the proof.
2. On a precision retry, double the requested bits up to the cap, trying
   the cap itself once. Charge a call before each evaluation. The bound
   controls requested precision and callback count. Arbitrary user code
   can still consume more memory, time or internal guard bits.
3. Test success before reporting exhaustion. Preserve the last certified
   result if the next step cannot complete. Never substitute a midpoint,
   a sum over only some panels or an estimated error.

## One real root

The [public API](../../docs/content/reference/calculus.md) accepts either
`bracket_root[f]` or `bracket_root[f, derivative]`. By default the latter
uses one remaining evaluation after the search to check uniqueness.
Pass `newton=True` to use the derivative during refinement as well.

```mojo
var result = calculus.bracket_root[f](
    a, b, width_bits=80, max_evaluations=128,
    context=BallContext(32, max_precision=128),
)
```

Require continuity on the closed interval. Report one root in a bracket.
An operation to enumerate every root would need a separate coverage
contract. The existence argument follows [NIST DLMF §3.8(iii)](https://dlmf.nist.gov/3.8#iii).

1. For equal endpoints, evaluate the point once per precision. A strict
   sign proves exclusion and an exact zero proves a root. Otherwise retry
   up to the budget. For a nondegenerate interval, check a finite
   enclosure on the whole interval before trusting a sign
   change. If the range excludes zero, the interval is root-free. If the
   range cannot be bounded, return unresolved in the first version. This
   rejects a sign change across the pole of `1/x` on `[-1, 1]`. A finite
   range by itself still leaves continuity as a caller obligation.
2. Evaluate the endpoints. A finite singleton zero proves a point root.
   Strict opposite signs prove existence. Equal signs alone yield
   `no_bracket`, even when the range contains zero. For example, `x²`
   on `[-1, 1]` has an even root. Retry uncertain endpoint signs up to
   the cap.
3. Bisect using the exact rational midpoint. Use
   `certainly_positive()`, `certainly_negative()`, or
   `is_exact() and midpoint().is_zero()`. An ambiguous sign cannot
   discard either half. Below `width_bits + 16` working bits, try one
   precision increase first. If still ambiguous, test the two quarter
   points. When both cuts retain the same exact midpoint, skip its
   evaluation until the precision changes. Accept an exact zero
   at any sample. Otherwise keep the narrowest proved sign change, breaking
   ties to the left. Accept a new bracket only if it contracts.
   If neither helps, increase precision until the cap is reached or
   work runs out. Stop with the old bracket if no step succeeds.
4. A derivative enclosure of one strict sign on the original interval
   proves strict monotonicity under the differentiability hypothesis.
   Together with existence this proves uniqueness there. A derivative
   enclosure containing zero gives no uniqueness conclusion.
5. Success requires a point root or exact width at most `2**(-width_bits)`.
   Each decisive bisection halves the width. The quarter-point fallback
   reduces it by at least a quarter when it succeeds. No unconditional
   convergence is promised for callbacks that keep returning inconclusive
   enclosures.

Read the proof from `RootResult.evidence()` and the stop reason from
`stop()`. Only a point or bracket gives `bounds()`. Uniqueness is an
additional claim about the original interval.

| Evidence | Permitted conclusion |
|---|---|
| `point(q)` | The function vanishes at this exact coordinate |
| `bracket(lo, hi)` | At least one root lies in the closed interval |
| `excluded` | The range proved the original interval root-free |
| `unresolved` | No assertion about existence or absence |

Use `goal_met`, `excluded` or `no_bracket` for a conclusive outcome
of the corresponding test. Use `domain_unresolved` for a failed range
guard. A bracket can accompany `evaluation_limit` or `precision_limit`.
Before a bracket exists those stops carry `unresolved`. A small residual or a
small Newton step never replaces the sign test.

### Optional interval Newton

After a sign change, check the derivative on the original interval.
Either strict sign proves uniqueness and permits Newton steps. Keep
the proved bracket separate from a trial interval `X`. For its midpoint
`m`, intersect `X` with `m − f(m)/f′(X)` and the current sign bracket.
Use the derivative bound computed **before** cutting at `m`. Repeat
only when the trial width drops by more than half.

Check a singleton image directly. For a positive width within half the
target, pad both proposed endpoints by one quarter of the target to
allow for rounding. Check only points still inside the proved bracket.
Each decisive callback updates the bracket immediately, even on the
last available call. Bisection handles any remaining work, including
nonfinite results, zero in a derivative enclosure and slow contraction.


## Finite real integration

The [integration API](../../docs/content/reference/calculus.md#bound-a-definite-integral)
accepts an integrable real function on an ordered interval. Equal
endpoints give exact zero without calling the function.

```mojo
var plain = calculus.integrate[f](a, b, abs_bits=16, max_evaluations=4096)
var smooth = calculus.integrate[f, fourth](
    a, b, abs_bits=40, max_evaluations=512, context=BallContext(96),
)
```

### Two rules for the same panel

Let `[l, r]` be an exact panel, `H = r - l`, `m = (l + r)/2` and `X`
a ball covering it. Write `F(q)` for the result on a ball enclosing a
point and `F(X)` for the result on the entire panel.

- **Range enclosure.** The integral lies in `H * F(X)` since its average
  is between the bounds on the function. This works without derivatives.
  [FLINT's integration algorithm](https://flintlib.org/doc/acb_calc/index.html)
  also uses interval ranges and bisection.
- **Simpson with a signed remainder.** Require four continuous derivatives
  on the panel and a callback giving an enclosure `D4(X)` of the fourth
  derivative throughout. With the full panel width, the enclosure from
  [NIST DLMF equation 3.5.6](https://dlmf.nist.gov/3.5.E6) is

  ```text
  H/6 * (F(l) + 4*F(m) + F(r)) - H**5/2880 * D4(X)
  ```

  Compute the weights as exact rationals. Use outward ball arithmetic for
  all weighted samples, the signed correction and the sum. The correction
  is exact before rounding for a known constant fourth derivative.
  If any input to this rule is nonfinite, try the range rule on that
  panel. A failed range evaluation leaves the panel unresolved.

Agreement between successive approximations cannot certify accuracy.
On `[0, 1]` the product of `(x - k/4)²` for `k = 0, …, 4` vanishes at all
five Simpson nodes used before and after a split. Both approximations
are zero while the integral is positive.

### Adaptive refinement

1. Keep a tree of exact panels. Resolve missing panels first, widest
   first, then refine the panel with the largest absolute contribution
   to the error radius. Break ties to the left. Bisect at the exact
   midpoint. Each node records the selected leaf in its subtree. Updating
   the sum also updates this selection in one walk to the root. The
   [sample cache](profiles/PACKED.md) identifies each midpoint by the panel
   that introduced it. Both subtrees reuse that slot at the same precision.
2. Replace a finite parent by the sum of both children only when both
   have valid enclosures. Recompute the path to the root with `ball.add`.
   Subtracting the parent ball from an old total would add its uncertainty
   again. Keep the tightest complete result seen so far. A split interrupted
   by the budget cannot invalidate it.
3. After a sweep's worth of splits without improvement, check whether
   the total or dominant panel is within four bits of working precision,
   or the requested starting precision was low. If a retry is indicated,
   rebuild the tree and sample cache at higher precision while keeping the
   best complete bound across passes. A broad range can stay unchanged
   for several bisections. Keep subdividing it. Treat `precision_limit`
   as a scheduling decision, never as a proof of divergence.
4. Require a finite total with `accuracy_bits() >= abs_bits`, so the
   absolute radius is at most `2**(-abs_bits)`, including for integrals
   near zero. `IntegralResult.enclosure()` gives the best complete bound
   with `goal_met` or the limit reached. If no complete cover exists,
   `unresolved_panel()` identifies the leftmost gap. A partial sum cannot
   stand in for the integral.

For the range rule, uniform shrinkage of the range widths as the mesh
shrinks suffices for convergence if arithmetic errors also tend to zero.
For Simpson, if `|f⁽⁴⁾| ≤ M` and the largest width is `h`, the absolute
truncation error of the uncorrected sum is at most
`M * sum(H**5)/2880 ≤ M * (b-a) * h**4 / 2880`. The actual certificate
also reflects how tightly the callback bounds the derivative and how
much rounding occurs. Neither method guarantees success for a fixed
precision or evaluation budget.

## What the probe established

Ran on Linux x86-64 with Mojo 1.3.0 (421b1046). Optimized and
AddressSanitizer builds passed with identical output. These are fixed
examples with independent reference bounds.

### Bracketing a root of `x² - 2` on `[1, 2]`

Starting at 24 bits, request width at most `2**-80`. In each case
the probe checked `lo² < 2 < hi²` using exact rational arithmetic.

| Precision cap | Call cap | Calls used | Final bits of precision | Final width | Reason |
|---:|---:|---:|---:|---:|---|
| 24 | 100 | 29 | 24 | 2⁻²³ | Precision cap |
| 128 | 10 | 10 | 24 | 2⁻⁷ | Call cap |
| 128 | 100 | 85 | 96 | 2⁻⁸⁰ | Goal met |

The first run checked both quarter points after the midpoint sign became
uncertain. Neither allowed a tighter bracket at the precision cap.
The last run used one range guard, two endpoint checks, 80 decisive
midpoints and two retries. The probe checked `2x > 0` separately on the
original interval, outside these counts. It also checked that evaluating
`3x - 1` at the midpoint of `[0, 2/3]` gave a ball straddling zero even at
256 bits, while the quarter points gave strict opposite signs. The probe
tests those signs separately from its bisection loop.

### Integrating `exp(x)` over `[0, 1]`

The public solver ran at 96 working bits with an 80-bit goal. These
budgets deliberately stop it early. Both rules count all parent and child
evaluations. Simpson uses four calls on the first panel. A complete split
then costs two new midpoints and two fourth-derivative bounds because the
three original points are already cached. The fourth derivative here is
also `exp`. Callback costs can differ. The table measures absolute
accuracy at equal call budgets, without timing the calls.

| Calls | Range bits | Simpson bits |
|---:|---:|---:|
| 4 | 1 | 11 |
| 16 | 3 | 21 |
| 64 | 5 | 31 |
| 193 | 6 | 38 |
| 768 | 8 | 48 |

The earlier uniform-grid experiment spent all 193 calls on the final
panels and obtained 7 and 41 bits respectively. The adaptive solver
also pays for deciding where to refine. With the default starting
precision of 56 bits, the [40-bit example](../../docs/examples/integrate.mojo)
reached its goal in 244 calls.

Every result contained an independent rational enclosure of `e - 1`.
The lower bound is the sum of `1/k!` for `k = 1, …, 40`. The upper bound
adds `1/(40 · 40!)` by bounding the tail with a geometric series.
Both rules also enclosed `1/6` for `x⁵` with fourth derivative `120x`.
At 256 bits, one range panel for the exponential still had radius above
`1/2`.

Run from the repository root on the development host.

```sh
mkdir -p build
pixi run --locked mojo build -O2 -j4 --Werror --fp-mode=contract=off \
    -I src experiments/certified_calculus/probe.mojo -o build/probe
build/probe
```

For the sanitizer build, replace `-O2` with `-O1 --sanitize=address`.

## Implementation order

1. **Bracketed roots, implemented.** The [tests](../../tests/test_calculus.mojo)
   cover zero-width inputs, exact roots, poles, equal signs, uncertain
   quarter points, multiple roots, optional uniqueness and budget
   exhaustion. The [example](../../docs/examples/bracket_root.mojo) also
   ran against the precompiled package.
2. **Integration, implemented.** The [tests](../../tests/test_integration.mojo)
   check cancellation, polynomials, the five-node counterexample, shared
   samples, missing domains, ties, slow range contraction and interruptions
   during splits and precision retries.
3. **Matched-accuracy measurements, completed.** The [original trial](results.csv)
   and [public solver results](refinement.csv) each cover 72 cases.
   The [worker](measure.mojo) uses public solvers throughout.
4. **Root refinement, implemented.** Symmetric quarter cuts reuse an
   inconclusive midpoint. Opt-in interval Newton shares the call budget
   and sign checks. Tests cover both derivative signs, vanishing slopes,
   slow contraction and interruptions before either endpoint check.
5. **Integration storage, profiled.** The [allocation study](profiles/README.md)
   measures the tree and sample cache separately. An experimental paged
   cache cut peak requested bytes by 40–42% on the three 80-bit cases.
6. **Packed sample pages, implemented.** The [stress comparison](profiles/PACKED.md)
   checks callback order and exact answers through 305 levels, precision
   retries, interrupted splits and mixed rules. A presence mask keeps
   rarely sampled pages compact.
7. **Single-panel Gauss–Legendre, prototyped.** The [analytic certificate
   and matched-accuracy comparison](gauss/README.md) cover seven orders
   and three entire integrands. The trial tries one panel before passing
   unused calls to the package solver. The public API is unchanged.
8. **Adaptive Gauss–Legendre, prototyped.** The [per-panel study](gauss/PANELS.md)
   reuses the package tree and compares two retry policies near a pole,
   a branch cut and with expensive certificates. Both singularities lie
   outside the real interval. Infinite intervals, singular integrals
   and enumeration of all roots need separate designs.
9. **Derivative-free fallback, prototyped.** The [range comparison](gauss/FALLBACK.md)
   covers a square-root endpoint without a finite fourth derivative,
   repeated refusals and four combinations of order and table precision.
10. **Adaptive table precision, prototyped.** The [combined build](gauss/SELECTION.md)
    starts with one of two grids and can switch to the finer one
    when the quadrature order or working precision increases.
11. **Retaining wider Gauss bounds, prototyped.** The [paired study](gauss/RETENTION.md)
    measures when a maximum-order enclosure helps and when the
    extra evaluations leave too few calls for other panels.
12. **Stopping on slow progress, prototyped.** The [plateau study](gauss/PLATEAU.md)
    measures the whole integral after successive rounds of subdivision.
    It tests how a single certificate on a smaller box can protect
    goals that become reachable only after several more splits.
13. **Adaptive Bernstein ellipses, prototyped.** The [ellipse study](gauss/ELLIPSE.md)
    tries a second analytic certificate before subdividing. The exp
    integral on `[0, 1]` reached 159 bits in 30 calls at a 155-bit goal.
14. **Higher-precision tables, compared.** The [grid comparison](gauss/GRIDS.md)
    measures when 256-bit cells recover missed goals, what a middle
    grid costs and how much work is spent switching grids.
15. **Order and remainder, compared.** The [selection study](gauss/POLICIES.md)
    separates the scheduling margin from the certified remainder. The
    [promotion study](gauss/PROMOTION.md) delays wider cells when the
    scaling of a root panel permits it.
16. **Exact breakpoints, implemented.** Both public overloads accept a
    list of rational cuts under one budget and global radius goal.
    See the [piecewise linear example](../../docs/examples/integrate_breakpoints.mojo).
17. **Mapped nodes, prototyped.** The [node and solver timings](gauss/NODES.md)
    support opt-in mapping for expensive functions on larger panels.
18. **Endpoint substitutions, prototyped.** The [adapter](substitution.mojo)
    removes a known inverse square-root weight on the unit interval.
    The [worked example](../../docs/examples/integrate_endpoint.mojo)
    uses only public operations.
19. **Reusing partitions, prototyped.** The [paired comparison](PARTITIONS.md)
    reuses exact cuts for related integrals while recomputing all
    function values and bounds. An unrelated control shows the cost
    of starting with too many panels.

## Checking endpoint substitutions

For a continuous factor `g`, substitute `x = t²` in the integral of
`g(x)/sqrt(x)` from ε to 1, then take ε down to zero. The omitted
part in the new coordinate has magnitude at most `2 sqrt(ε) max |g|`
and tends to zero. The transformed callback evaluates `2g(t²)` over
the whole interval, including zero. For the right endpoint use
`2g(1 − t²)` after reversing the limits. No tail is discarded.
The adapter takes only the regular factor. A derivative bound, when
available, must apply to the transformed integrand.

The checks cover both orientations, an unresolved factor, a one-call
range enclosure, two four-call Simpson integrals and π/2 from the
factor `1/(1+x)`. The derivative bound in the last check follows from
the partial fractions of `2/(1+t²)`. Run them from the repository root.

```sh
pixi run --locked mojo run --fp-mode=contract=off -I src experiments/certified_calculus/substitution.mojo
```
