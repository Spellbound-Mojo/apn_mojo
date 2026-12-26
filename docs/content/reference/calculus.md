# apn_mojo.calculus

Use [`bracket_root`](#bracket_root) to enclose one real zero or
[`integrate`](#integrate) to bound a definite integral. Both accept exact
endpoints and a callback that encloses the function over a [ball](ball.md).

```text
from apn_mojo import Ball, BallContext, ball, calculus
```

## Quick lookup

| What you want to do | Use |
|---|---|
| Find one root | [`bracket_root[f]`](#bracket_root) |
| Check uniqueness on the input interval | [`bracket_root[f, derivative]`](#bracket_root) and `result.unique_on_input()` |
| Try interval Newton steps | [`bracket_root[f, derivative]`](#bracket_root) with `newton=True` |
| See whether a root exists | [`RootEvidence`](#RootEvidence) from `result.evidence()` |
| Get the exact endpoints | [`RootResult`](#RootResult) and `result.bounds()` |
| Check whether the width goal was reached | [`RootStop`](#RootStop) from `result.stop()` |
| Integrate using function ranges | [`integrate[f]`](#integrate) |
| Integrate a smooth function given its fourth derivative | [`integrate[f, fourth]`](#integrate) |
| Try Gauss–Legendre quadrature with an analytic bound | [`integrate[f, analytic_bound=proof]`](#supply-an-analytic-bound) |
| Get a complete integral or locate a missing panel | [`IntegralResult`](#IntegralResult) and `result.enclosure()` or `result.unresolved_panel()` |
| Check the absolute accuracy goal | [`IntegralStop`](#IntegralStop) from `result.stop()` |
| Inspect cost | `result.evaluations()` and `result.precision()` |

## Write a reliable callback

- Use the same real function for every evaluation. Enclose
  **every** value on the argument ball, including any rounding beyond
  the exact endpoints. Use the given `context` for ball arithmetic.
- Return `Ball.indeterminate()` if the argument leaves the domain.
  In a root search, a nonfinite range over an interval of positive width gives
  `domain_unresolved`. For equal endpoints the solver checks just that
  point and retries an inconclusive value up to the budget.
  This protects against treating the sign change of `1/x` across zero as
  a root. You remain responsible for continuity.
- Pass `max_evaluations` to bound the number of callback calls, including
  retries. Use [`BallContext`](ball.md#BallContext) to set the starting
  and maximum requested midpoint precision. Exceptions from the callback
  propagate to the caller.

<!-- api: calculus -->

## Enclose the positive square root of two

On `[1, 2]`, the function `x² - 2` changes sign and its derivative `2x`
is positive. First use bisection to find a bracket of width at most
`2⁻¹²` with exact [rational](rational.md) endpoints. Then try interval
Newton to reach `2⁻¹²⁸` within the same call budget.

<!-- example: docs/examples/bracket_root.mojo -->

## Interpret a root certificate

| `result.evidence()` | What you can conclude |
|---|---|
| `point` | Both endpoints equal an exact root. |
| `bracket` | At least one root lies between the endpoints. |
| `excluded` | The function has no root on the input interval. |
| `unresolved` | The search could establish neither existence nor absence. |

Only `point` and `bracket` give you bounds. A bracket remains valid if
the search stops at `evaluation_limit` or `precision_limit`. Check for
`RootStop.goal_met` before relying on the requested width. If you need
one root with a proof of uniqueness, check `unique_on_input()` too.
By default the solver uses bisection and spends at most one remaining
call checking the derivative over the **original** interval. A derivative
enclosure that touches zero leaves uniqueness open.

Equal endpoint signs can hide roots. For example, `x²` has a root at
zero on `[-1, 1]` and gives `no_bracket`. Only a finite enclosure
excluding zero proves absence.

## Choose a refinement method

Bisection works without a derivative. If a midpoint sign stays uncertain,
the solver tries the quarter points. When both cuts preserve the same
midpoint, it reuses the inconclusive result until the precision changes.
This helps with roots like `1/3` that have no finite binary representation.

Try `newton=True` for high accuracy when the derivative is cheap to
enclose and has a strict sign throughout the input. Each interval Newton
step uses a derivative enclosure and a function value at the midpoint.
Both count toward `max_evaluations`. The solver checks proposed endpoints
before returning a tighter bracket. If a derivative bound fails or a
step makes too little progress, bisection resumes from the last proved
bracket. A tight budget can run out before both signs are checked.

## Bound a definite integral

The integral of `exp(x)` from zero to one is `e - 1`. Its fourth
derivative is also `exp(x)`, so you can use the same callback twice.
Here `abs_bits=40` asks for an absolute error radius at most `2⁻⁴⁰`
around the returned midpoint.

<!-- example: docs/examples/integrate.mojo -->

Choose the rule based on what you know about the integrand.

| Call | What you must establish | How the solver bounds one panel |
|---|---|---|
| `integrate[f]` | The function is integrable on the closed interval. | Multiply the exact panel width by an enclosure of the function over the whole panel. |
| `integrate[f, fourth]` | Each piece has four continuous derivatives, with one-sided derivatives at its endpoints. The second callback encloses the fourth derivative on every argument ball. | Apply Simpson's rule with a signed remainder. For full width `H`, subtract the fourth derivative enclosure times `H⁵/2880`. |
| `integrate[f, analytic_bound=proof]` | The range rule applies. Each accepted proof certifies an analytic extension and bounds its modulus on the given rectangle. | Try Gauss–Legendre quadrature. Use the range rule as fallback. |
| `integrate[f, fourth, analytic_bound=proof]` | Both the Simpson hypotheses and the analytic proof contract hold. | Try Gauss–Legendre quadrature with Simpson and range fallbacks. |

The solver bisects uncovered panels first, then the panel with the
largest error radius. Adjacent Simpson panels share samples at the same
precision. If a required bound is nonfinite or too few calls remain,
the solver tries the range rule. If refinement stalls near the working
precision, it retries at higher precision while keeping the best bound
already found. A wide range may need several subdivisions to shrink.

Check `result.stop() == calculus.IntegralStop.goal_met` before relying
on the requested accuracy. A budget limit can leave a wider, valid
`enclosure()` of the **whole** integral. If no complete bound was found,
`enclosure()` returns `None` and `unresolved_panel()` gives the exact
endpoints of the leftmost gap. This can happen when an argument ball
extends outside the domain, even for an integrable function.

### Provide an analytic bound { #supply-an-analytic-bound }

When you can cheaply bound a complex extension, Gauss–Legendre quadrature
can reach high accuracy in a single panel. For the same exponential
integral, the identity `|exp(x + iy)| = exp(x)` gives a bound on a
rectangle from its right edge. The real callback still evaluates every
quadrature node.

<!-- example: docs/examples/integrate_analytic.mojo -->

The keyword-only compile-time parameter `analytic_bound` takes a callback
with a `ComplexBall` argument and the same `context` keyword as `f`.
Its `Optional[Rational]` result makes two promises when it contains a
value. The same function extends analytically to a neighborhood of the
**entire closed rectangle**, and the returned nonnegative value bounds
its modulus everywhere on that rectangle. The rectangle can extend
outside the integration interval. A finite complex evaluation alone
cannot establish analyticity.

Return `None` when either promise is uncertain, including near possible
poles or branch cuts. A negative bound or a raised error aborts the
solve. An incorrect proof can invalidate the result. Omitting the
parameter keeps the real-only algorithm.

The solver chooses the order and can request a new proof on a larger
rectangle. If the first order costs too many calls on the whole
interval, the solver can try a smaller order with a fresh proof.
This extra attempt sets aside one call to bound the function's range
in case a node fails.
An affordable first order can still use the full budget.

If you pass a fourth derivative, the solver may evaluate it before
trying the smaller order. A loose analytic bound can make even that
order expensive. At modest accuracy, the solver can reuse the derivative
bound for Simpson's rule and refine the result by subdivision.

When the integrand equals its fourth derivative, as with `exp`, you can
pass the same callback in both positions. The solver can then use one
interval evaluation for both the derivative and the range fallback.
With distinct callbacks, the solver reserves a separate call for the range.

The enclosure includes the analytic remainder, node and
weight uncertainty, and arithmetic rounding. Every proof attempt,
real node and fallback evaluation counts toward the same limit. When a
last node fails, the remaining budget can be too small for fallback.
Check the returned coverage even if a smaller budget worked before.

Near a pole, the solver may need several subdivisions to obtain its
first complete bound. With an analytic bound, it can reserve calls for
those subdivisions while a piece remains unresolved. A complete bound
can still be wide. Check `stop()` before relying on the requested accuracy.

### Split at a known kink

Pass `breakpoints` as a strictly increasing list of exact `Rational`
values inside the interval. The solver starts with one panel per piece
and shares the call limit and absolute radius goal across all pieces.
For example, repeated halving of [0, 1] can never land exactly on 1/3.
Splitting there makes both pieces of `abs(x − 1/3)` linear. Their fourth
derivatives are zero and the exact integral is 5/18.

<!-- example: docs/examples/integrate_breakpoints.mojo -->

With an analytic bound, the solver uses the widths of the initial pieces
to choose Gauss orders. A wide piece may use more of the error allowance.
When you also pass a fourth derivative and the budget permits, the
solver sets aside enough calls to try Simpson's rule on each remaining
piece. Only the radius of the complete enclosure determines success.

For Simpson's rule the pieces must agree on their shared endpoint value.
Enclose the fourth derivatives of all pieces touched by the argument
ball, including their one-sided limits. At a jump use `integrate[f]`
and enclose all values on each argument ball. A breakpoint does not
prevent a rounded ball from extending across the boundary.

### Remove a square-root singularity

For a continuous factor `g` on [0, 1], the integral of `g(x)/sqrt(x)`
converges even though the expression can be undefined at zero.
Set `x = t²` and simplify the product with `dx = 2t dt` before writing
the callback. The new integrand `2g(t²)` has the finite value `2g(0)`
at zero. For `g(x)/sqrt(1 − x)`, set `x = 1 − t²` and reverse the
limits to obtain `2g(1 − t²)` on [0, 1].

Here `g(x) = 1 + x`, so the transformed integrand is quadratic.
The fourth derivative you supply must bound the derivative **after**
substitution. Use the range rule if you only know continuity.

<!-- example: docs/examples/integrate_endpoint.mojo -->

This argument depends on the known weight and the continuous factor.
Check that the substitution accounts for the full interval and that
your callback encloses the continuous extension on rounded inputs.
