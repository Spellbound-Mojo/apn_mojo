# Adaptive integration in APN and other numerical libraries

Research note, 23 December 2026. The timings below come from the original
APN experiments. The [follow-up comparison](gauss/POLICIES.md) measures
the proposed order selection and tighter remainder.

**Keep one adaptive tree. Give the experimental Gauss rule a better choice
of panel cost.** For the integral of exp on [0, 1], APN spent 41 calls
at 153 requested bits and only 30 at 154. The extra bit forced it to
consider a cheaper rule. [FLINT's selector](https://github.com/flintlib/flint/blob/cfb78cbe91b6c0641f88475240600dfddbb54973/src/acb_calc/integrate_gl_auto_deg.c#L265-L338)
suggests how to find that rule earlier.

## What changes when you ask for a certificate

A panel is one subinterval. An algorithm can split it, use more quadrature
points, increase arithmetic precision, or change variables. These decisions
can use estimates. APN's success condition requires a complete enclosure
with absolute radius at most `2^(-abs_bits)`, including all rounding.
This guarantee depends on the caller meeting the callback contracts.

The [public integrator](../../src/apn_mojo/calculus/integration.mojo)
already has most of the scheduling machinery. It prioritizes missing
coverage, then the largest leaf radius. Each tree path updates the next
candidate and the sum together, retaining a tighter parent bound when
children fail to improve it. Precision retries preserve the best complete
result. A separate heap would duplicate part of this work.

The public rules enclose the function range or use Simpson's rule with
a signed fourth-derivative enclosure. The [Gauss experiment](gauss/README.md)
adds a third option when a callback certifies analyticity and a magnitude
bound over a complex rectangle. A refusal leaves the real rules available.

## Numax 0.4.0

This is the version in the [APN adapter](../../interop/numax/README.md).
Numax separates a [fixed Gauss–Legendre rule](https://github.com/ehsanmok/numax/blob/v0.4.0/numax/integrate/_array/quadrature.mojo#L63-L133)
from its [adaptive host driver](https://github.com/ehsanmok/numax/blob/v0.4.0/numax/integrate/integrate.mojo#L72-L206).
The generic rule computes nodes and weights at compile time. The driver
evaluates the scalar function in Float64 and keeps a stack of intervals.

1. Compute an eight-point Gauss estimate on the panel and one on each
   half. The node count is configurable.
2. Take the absolute difference between the whole and the sum of the
   halves. Compare it with the panel's fraction of the absolute tolerance,
   proportional to width. The default tolerance is `1e-10`.
3. Accept the sum of the halves or push both halves for further work.
   Report the total, summed error estimates, accepted panel count and a
   convergence flag. The default threshold of 2,048 accepted panels
   forces acceptance of remaining work, so pending panels can take the
   count above the threshold.

Each visit costs 24 samples at the default order. The stack stores only
endpoints, so a child recomputes the estimate its parent just obtained.
Passing that estimate down would reduce each subsequent visit to 16 new
samples for a pure integrand at unchanged precision. APN already reuses
shared Simpson samples. Its Gauss nodes generally change after a split.

[Numax `quad_vec`](https://github.com/ehsanmok/numax/blob/v0.4.0/numax/integrate/integrate.mojo#L209-L283)
accepts breakpoints for a scalar integral. It sorts interior cuts, skips
empty pieces and allocates equal tolerance shares across the listed
pieces. This is a useful interface for known features.

### A feature all 24 samples miss

Consider `max(0, 1 − 200 |x − 1/2|)` on [0, 1]. Its triangular peak has
height 1, half-width 0.005 and area **1/200**. The nearest sample to the
center is on a half panel, at distance `(1 − 0.9602898565)/4 ≈ 0.00993`
from it. All three estimates and their difference are zero. This follows
from the eight-point nodes, independently of the tolerance. Supplying
cuts at 99/200, 1/2 and 101/200 exposes the four linear pieces.

This is an analysis of the rule. APN's [Simpson regression](../../tests/test_integration.mojo#L343-L349)
covers the same failure mode with a smooth polynomial whose sampled values
vanish and whose exact integral is positive. Agreement can guide scheduling.
Only an independent bound can justify a certified result.

## How other packages adapt

The descriptions of Mathematica and Maple follow their published
user documentation. Automatic method choices can depend on the input.

| System | How it decides what to do next | Lesson for APN |
|---|---|---|
| Mathematica [`NIntegrate`](https://reference.wolfram.com/language/tutorial/NIntegrateIntroduction.html) | Symbolic preprocessing can split piecewise expressions. The usual [global strategy](https://reference.wolfram.com/language/tutorial/NIntegrateIntegrationStrategies.html.en) bisects the largest estimated error using a heap, often with a [Gauss–Kronrod rule](https://reference.wolfram.com/language/tutorial/NIntegrateIntegrationRules.html). It monitors repeated failure to reduce error. | Separate preprocessing, scheduling and panel evaluation. Keep [working precision and accuracy goals](https://reference.wolfram.com/language/ref/NIntegrate.html) distinct. |
| Maple [`evalf(Int(...))`](https://www.maplesoft.com/support/help/view.aspx?path=evalf%2FInt) | Eligible problems start with hardware-precision NAG routines. The native route usually starts with Clenshaw–Curtis. Slow convergence can trigger symbolic analysis, interior splits, double-exponential quadrature near endpoints or adaptive Gaussian rules. Maple can increase working precision. | Maple explicitly excludes procedure and operator inputs from symbolic singularity handling. APN callbacks likewise benefit from caller-supplied breakpoints. |
| Symbolica [`NumericalIntegrator`](https://symbolica.io/docs/numerical_integration/) | VEGAS adapts sampling density by moving bin boundaries along each dimension using variance information. Discrete grids can select channels. The result includes a mean, statistical error and chi-squared diagnostic. | Its sample, evaluate, update cycle separates batched work from scheduling. Keep statistical uncertainty separate from ball radii. |
| [SciPy / QUADPACK](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.quad.html) | Ordinary finite unweighted integrals without cuts use QAGSE, with 21-point Gauss–Kronrod, global refinement and extrapolation. Known cuts, infinite limits and weights select specialized routines. [`quad_vec`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.quad_vec.html) can split several high-error intervals together. | Start with explicit problem information. Extrapolated estimates alone cannot certify a tail. |
| [Julia QuadGK](https://juliamath.github.io/QuadGK.jl/stable/api/) | An embedded Gauss rule reuses a subset of the Kronrod samples to estimate error. The largest error gets split. Higher orders suit smooth high-precision inputs. It accepts cuts, batched evaluations and a previous partition. | Reuse partition geometry for related solves. Recompute enclosures when the function or precision changes. |
| [GSL CQUAD](https://www.gnu.org/software/gsl/doc/latex/gsl-ref.pdf#page=220) | Raises Clenshaw–Curtis degree or splits, using differences between successive interpolating polynomials to estimate error. | Compare order increases against subdivision. APN can make that decision from its own analytic bounds. |
| [mpmath](https://mpmath.org/doc/current/calculus/integration.html) | Defaults to tanh–sinh, useful near endpoint singularities. Offers Gauss–Legendre for smooth problems, cached nodes and separate adaptive subdivision. | A transformed rule needs a certified change of variables, discretization bound and any omitted tails. Start with a known substitution when possible. |

## FLINT/Arb is the closest reference

[Johansson's account of the Petras algorithm](https://arxiv.org/pdf/1802.07942#page=2)
and the [FLINT 3.7.0-dev manual](https://flintlib.org/doc/algorithms/ball-arithmetic/integration.html)
describe a rigorous combination of subdivision and adaptive Gauss order.

- The [driver](https://github.com/flintlib/flint/blob/cfb78cbe91b6c0641f88475240600dfddbb54973/src/acb_calc/integrate.c#L175-L241)
  first tries a direct range enclosure. If it is too wide, the algorithm
  looks for a certified Gauss panel and can bisect on failure. It supports
  a stack or an optional priority queue.
- The [order search](https://github.com/flintlib/flint/blob/cfb78cbe91b6c0641f88475240600dfddbb54973/src/acb_calc/integrate_gl_auto_deg.c#L265-L338)
  explores increasing rectangles enclosing Bernstein ellipses. Each
  successful proof gives a bound on the integrand. FLINT keeps the
  smallest feasible node count across candidates and evaluates the
  winning rule once. It [caches nodes and weights](https://github.com/flintlib/flint/blob/cfb78cbe91b6c0641f88475240600dfddbb54973/src/acb_calc/integrate_gl_auto_deg.c#L96-L124)
  by order with reusable precision.
- The [API](https://flintlib.org/doc/acb_calc/index.html) distinguishes
  convergence from enclosure validity. Local relative targets can be
  optimistic under cancellation. Keep APN's whole-integral radius test,
  explicit gaps and strict count of calls across all attempts.

### A tighter error bound using the same certificate

Let `n` count nodes, `h` be the panel half-width, and `M` bound the
original function on the certified rectangle. Write the truncation
bound as `C(ρ) h M ρ^(−2n)`. The factor `h` comes from rescaling the
interval. The [experimental rule](gauss/rule.mojo#L45-L85) uses the
conservative constant 50 from Johansson.

[Trefethen's Theorem 4.5, equation 4.14](https://people.maths.ox.ac.uk/trefethen/CC.pdf#page=11)
counts nodes as the paper's index plus one. In APN's convention it gives
the first inequality in [FLINT's Theorem 1](https://flintlib.org/doc/algorithms/ball-arithmetic/integration.html).
The [C implementation](https://github.com/flintlib/flint/blob/cfb78cbe91b6c0641f88475240600dfddbb54973/src/acb_calc/integrate_gl_auto_deg.c#L305-L330)
uses the second, looser inequality.

| Coefficient | ρ = 4 | ρ = 8 |
|---|---:|---:|
| Theorem, `64 ρ² / (15 (ρ² − 1))` | 1024/225 ≈ 4.551 | 4096/945 ≈ 4.334 |
| C implementation, `64 ρ / (15 (ρ − 1))` | 256/45 ≈ 5.689 | 512/105 ≈ 4.876 |

**Test the integer 5 for the two supported ellipses.** It dominates both
values in the theorem row. This reduces the truncation allowance consumed
by a fixed rule tenfold, about 3.32 bits, with the same certificate. The
simplification needs its own check if smaller ellipses are introduced.
Node and weight uncertainty, arithmetic rounding and the final radius
test still apply. With orders spaced four nodes apart, many requests
will choose the same order.

### Why the selector matters

The [existing timings](gauss/ellipse_times.csv) for exp on [0, 1] use
the range fallback, expansion enabled and a 65,535-call limit.

| Requested bits | Achieved bits | Total calls | Median milliseconds |
|---:|---:|---:|---:|
| 153 | 153 | 41 | 0.676 |
| 154 | 159 | 30 | 0.476 |
| 155 | 159 | 30 | 0.482 |

The [current selector](gauss/rule.mojo#L238-L268) stops when the small
ellipse fits. For a 155-bit target, take conservative bounds `M₄ = 5`
and `M₈ = 13`. The right edges are 25/16 and 81/32 respectively and
the modulus of exp is the exponential of the real part. With `h = 1/2`,
the following predictions use only the truncation formula.

| Candidate | Bound with 50 | Bound with 5 | Calls through node evaluation |
|---|---:|---:|---:|
| ρ = 4, 40 nodes | 125 × 2⁻¹⁶⁰ | 12.5 × 2⁻¹⁶⁰ | 1 proof + 40 nodes = 41 |
| ρ = 8, 28 nodes | 325 × 2⁻¹⁶⁸ | 32.5 × 2⁻¹⁶⁸ | 2 proofs + 28 nodes = 30 |

The goal is 32 × 2⁻¹⁶⁰. With 5, the first candidate passes the screen
and the current policy would skip the cheaper second candidate.
The 41 calls are a prediction for the initial panel. The 30-call
result with 50 is measured. Neither count includes an unused fallback
reserve. The [earlier expansion study](gauss/ELLIPSE.md) also found
that indiscriminate probes can spend enough calls to lose a goal.

## Suggested experiments in order

1. **Compare four configurations.** Cross coefficients 50 and 5 with
   first-fit and cost-based selection. Start with a root-only comparison
   to isolate the effect. Before probing a larger box, reserve the first
   candidate and real fallback. Estimate possible node savings from
   the first bound, charge the actual second proof and keep the first
   candidate available if the probe fails. Require a fresh proof for
   the larger box. Track both calls and time since one complex proof
   can cost more than several real evaluations.
2. **Isolate grid promotion.** Hold the selection policy fixed. In the
   [grid study](gauss/GRIDS.md), moving from 176 to 177 requested bits
   increased the three-grid median from 0.595 to 0.812 ms. Both reached
   183 bits in 34 calls. At 177 bits keep arithmetic at 193 bits and
   test 192-bit certified cells before promotion. Both initial grid
   choice and [the evaluation check](gauss/rule.mojo#L88-L104) can
   promote. Account for any repeated calls and keep the scaled-exp
   controls that [needed wider cells](gauss/SELECTION.md).
3. **Seed one tree with exact rational breakpoints.** Keep one budget
   and one global error check. For unequal initial widths, allocate
   provisional absolute tolerances by width. A cut alone cannot justify
   smoothness at a jump. Require valid one-sided extensions for a
   smooth rule or keep the range fallback. Reuse endpoint samples only
   when their values agree by contract.
4. **Batch fixed nodes if profiling supports it.** Preserve scalar
   definitions, use existing batch execution, charge each logical
   evaluation and keep a deterministic reduction order. Measure this
   before introducing concurrent subdivision.

For each change, compare complete coverage, goals met, stop reasons,
certified radii, callback counts by kind and wall time at equal budgets.
Include expensive and refused proofs, nearby poles and branch cuts,
large scaling, cancellation, the hidden peak and budgets just below
and above each spending threshold. Check enclosures against independent
references. A smaller truncation term alone is insufficient evidence
of a faster solve.
