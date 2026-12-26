# Certified roots and integrals

Use [`apn_mojo.calculus`](../reference/calculus.md) when you need a
mathematically verified bracket around a real root or a guaranteed enclosure of
a definite integral. Both solvers accept exact `Rational` (or integer)
endpoints and pure callbacks that evaluate your function over a [`Ball`](../reference/ball.md).

## Enclose a real root

To find a root of $f(x) = x^2 - 2$ on $[1, 2]$, write a callback that takes a
`Ball` and keyword `context: BallContext` and returns a `Ball` enclosing all
values of $f$ on that interval. Pass it to `calculus.bracket_root[f]`:

- Bisection needs only `f` and narrows the exact rational endpoints until the
  bracket width is at most $2^{-\text{width\_bits}}$.
- Passing a derivative callback `calculus.bracket_root[f, derivative]` lets the
  solver check uniqueness across the original interval (`result.unique_on_input()`),
  and setting `newton=True` enables interval Newton steps for rapid high-precision
  convergence.

<!-- example: docs/examples/bracket_root.mojo -->

Always inspect two fields on [`RootResult`](../reference/calculus.md#RootResult):

1. **`result.evidence()`** tells you what was proved (`point`, `bracket`,
   `excluded`, or `unresolved`). Only `point` and `bracket` carry `bounds()`.
2. **`result.stop()`** tells you why the solver stopped (`goal_met`,
   `evaluation_limit`, `precision_limit`, `no_bracket`, `excluded`, or
   `domain_unresolved`). A bracket returned at a budget limit is still a valid
   enclosure—it is just wider than requested.

## Bound a definite integral

Pass an integrand callback to `calculus.integrate[f]` (range rule) or include
a fourth-derivative callback `calculus.integrate[f, fourth]` (Simpson's rule
with a certified signed remainder) to enclose $\int_a^b f(x)\,dx$ within
absolute error radius $2^{-\text{abs\_bits}}$:

<!-- example: docs/examples/integrate.mojo -->

- Check `result.stop() == calculus.IntegralStop.goal_met` before relying on
  the requested accuracy.
- `result.enclosure()` returns `Some(Ball)` whenever the whole interval was
  covered (even if a budget limit stopped refinement early), or `None` if part
  of the interval could not be enclosed—in which case `result.unresolved_panel()`
  gives the exact rational endpoints of the leftmost gap.

## Going faster and handling kinks

When an integrand is smooth or has known structure, three tools in
[`apn_mojo.calculus`](../reference/calculus.md) tighten enclosures dramatically:

- **Analytic bounds (`analytic_bound=`):** If your function extends
  analytically to a complex rectangle and you can bound its modulus on a
  `ComplexBall`, Gauss–Legendre quadrature can reach high precision in one
  panel. See [Provide an analytic bound](../reference/calculus.md#supply-an-analytic-bound).
- **Exact breakpoints (`breakpoints=`):** Split at known kinks or corners (like
  $x = 1/3$ for $|x - 1/3|$) so binary halving never stalls on a non-dyadic
  point. See [Split at a known kink](../reference/calculus.md#split-at-a-known-kink).
- **Endpoint substitutions:** Rewrite integrable square-root singularities like
  $g(x)/\sqrt{x}$ via $x = t^2$ into smooth integrands before calling
  `integrate`. See [Remove a square-root singularity](../reference/calculus.md#remove-a-square-root-singularity).

See the [`apn_mojo.calculus` API reference](../reference/calculus.md) for the
full callback contracts, stopping codes, and cost inspection (`evaluations()`
and `precision()`).
