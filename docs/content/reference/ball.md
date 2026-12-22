# apn_mojo.ball

Guaranteed interval arithmetic for real numbers. A `Ball` stores a midpoint $m$
and a nonnegative radius $r$, representing every real number in $[m - r, m + r]$.
Every operation tracks both input uncertainty and rounding error so the result
always encloses every mathematically possible answer.

Start with [Calculations with guaranteed bounds](../tutorial/balls.md) for a
step-by-step introduction.

```text
from apn_mojo import Ball, BallContext, BallOrder, compare, to_float_if_certain
from apn_mojo import ball  # single-family functions for vmap / lift
```

## Quick lookup

| What you want to do | Use |
|---|---|
| **Create balls & pick midpoint precision** | [`Ball`](#Ball), [`BallContext`](#BallContext), [`BallOrder`](#BallOrder) |
| **Compare & test intervals** | [`compare`](#compare), [`contains`](#contains), [`contains_ball`](#contains_ball), [`contains_zero`](#contains_zero), [`overlaps`](#overlaps) |
| **Combine, split & certify to `Float`/`Integer`** | [`hull`](#hull), [`intersection`](#intersection), [`split`](#split), [`to_float_if_certain`](#to_float_if_certain), [`floor_if_certain`](#floor_if_certain), [`ceil_if_certain`](#ceil_if_certain), [`simplest_rational_in`](#simplest_rational_in) |
| **Canonical constant balls** | [`pi_ball`](#pi_ball), [`euler_e_ball`](#euler_e_ball), [`ln2_ball`](#ln2_ball), [`log2_10_ball`](#log2_10_ball), [`euler_gamma_ball`](#euler_gamma_ball), [`catalan_ball`](#catalan_ball), [`canonical`](#canonical) |
| **Significance helpers** | [`radius_for_relative_digits`](#radius_for_relative_digits), [`bits_to_digits`](#bits_to_digits), [`digits_to_bits`](#digits_to_bits), [`propagation_bound`](#propagation_bound) |
| **Probability and information** | [`logaddexp`](#logaddexp), [`log_expit`](#log_expit), [`logit`](#logit), [`entr`](#entr), [`kl_div`](#kl_div) ([full table](#api-probability-and-information)) |
| **Elementary & special functions** | [Elementary functions](#api-elementary-functions), [Special functions](#api-special-functions) |

## Kinds, precision and exactness

- **Finite balls:** `[m - r, m + r]`, where `midpoint()` is a `Float` at your
  chosen precision and `radius()` has a 30-bit significand that always rounds
  upward. A radius of `0` represents an exact point.
- **Unbounded & indeterminate balls:** An unbounded ball contains all real
  numbers. An indeterminate ball means no finite bound can be guaranteed—usually
  because part of the input fell outside the function's domain (such as dividing
  by a ball containing zero or taking `sqrt` of a ball reaching below zero; a
  lower bound of exactly `0` is allowed).
- **Midpoint precision:** Pass `context=BallContext(precision)` to choose
  midpoint bits. Without one, operations use the widest midpoint precision among
  `Ball` and `Float` operands (exact integers and rationals start at 128 bits by
  default). Rounding error is added to the radius only when the midpoint actually
  rounds.

## Comparisons and sets

Balls intentionally omit `<` and `==` because overlapping intervals don't have a
single yes/no order. Instead:

- Use `compare(a, b)` to get one of the five [`BallOrder`](#BallOrder) cases
  (`less`, `equal`, `greater`, `overlap`, `undefined`).
- Use the `certainly_*` methods (`certainly_lt`, `certainly_positive`, etc.)
  when you need a guarantee that holds for *every* point in the interval.
- Use `contains`, `contains_ball`, and `overlaps` to test exact endpoints,
  `hull(a, b)` to cover both intervals (including any gap between them), and
  `intersection`, `split`, `floor_if_certain`, `ceil_if_certain`,
  `round_half_even_if_certain`, and `simplest_rational_in` for set and rounding
  work.

## Batches of balls

`Batch[Ball]` supports shapes, views, masks, `batch.*` functions (`batch.add`,
`batch.exp`, `min`, `max`, `cumsum`, `cumprod`), and mapping through `vmap` or
`lift` with `BallContext`. Ball batches do not have arithmetic operators or
batch JSON. You can also map exact batches into balls, e.g.
`vmap[ball.sqrt]()(integers, context=BallContext(64))`.

## Elementary functions

Every elementary function in `apn_mojo.float` has a `Ball` counterpart enclosing
every output point. Monotone functions evaluate at both endpoints; `sin` and
`cos` bound the derivative and stay within `[-1, 1]`. Inputs crossing a domain
boundary or pole return an indeterminate ball; `atan2` returns `[0 +/- pi]` when
a rectangle crosses the negative real axis.

Unlike `Float` functions, `Ball` functions do not raise when hitting
`BallContext.max_precision`—they fall back to a valid wider bound (such as
`[0 +/- 1]` for `sin`/`cos`) or indeterminate (`tan`).

## Constants and canonical balls

`pi_ball(p)`, `euler_e_ball(p)`, `ln2_ball(p)`, `log2_10_ball(p)`,
`euler_gamma_ball(p)`, and `catalan_ball(p)` return the canonical ball
`[round_down(c, p), round_up(c, p)]`—depending only on the constant and `p`.

`canonical(b, p)` narrows a cached high-precision ball to precision `p` (or
returns `None` if `b` is too wide), making constant caching straightforward.
`to_float_if_certain(b, context=c)` returns `Some(Float)` only when every point
in `b` rounds to the exact same `Float`.

## Probability bounds

The [probability functions](#api-probability-and-information) enclose the
result over the full input intervals. `logit` needs an interval strictly
inside $(0, 1)$. The sigmoid `expit` maps an unbounded input to $[0, 1]$.
For an input spanning zero to one, `entr` includes the interior maximum
$1/e$ even though both endpoints give zero.

An exact zero multiplier makes `xlogy` and `xlog1py` zero. Otherwise the
logarithm argument must stay positive throughout. `entr` requires
nonnegative weights. For `rel_entr` and `kl_div`, the first weight must be
nonnegative and the reference strictly positive. When the first weight
is exactly zero, a nonnegative reference suffices. The results then
enclose zero and the reference, respectively. Inputs outside these
domains give an indeterminate ball.

## Special functions

All `scipy.special` functions from `apn_mojo.float` have enclosing `Ball`
versions. Monotone pieces evaluate at endpoints; oscillatory or non-monotone
regions widen by derivative bounds. A ball containing a pole or leaving the
domain returns an indeterminate ball.

## Significance arithmetic

Need Mathematica-style relative-precision tracking? `radius_for_relative_digits(m, d)`
computes $|m| \cdot 10^{-d}$ rounded up to the 30-bit radius format (raises for
zero midpoint). `bits_to_digits(b)` and `digits_to_bits(d)` convert precisions
as balls, and `propagation_bound["exp"](m, r)` returns the derivative error term
for `exp`, `expm1`, `exp2`, `log`, `log2`, `log10`, `log1p`, `sin`, `cos`,
`atan`, `tanh`, `asinh`, and `atanh`. See
[Precision and accuracy](../guides/precision.md) for practical guidance.

## Text, keys and scope

Balls support text parsing/formatting, `same_representation`, `stable_hash`, and
[`BallKey`](conversion.md#BallKey) for `Dict` keys.

JSON is a version-1 record preserving the exact stored midpoint and 30-bit
radius (`Ball.from_json(x.to_json())` matches the representation exactly):

```json
{"version":1,"family":"ball","kind":"finite",
 "midpoint":{"version":1,"family":"float","precision":"53","emin":"-4611686018427387904","emax":"4611686018427387903","class":"finite","sign":"+","significand":"4503599627370496","exponent":"1"},
 "radius":{"version":1,"family":"float","precision":"30","emin":"-4611686018427387904","emax":"4611686018427387903","class":"finite","sign":"+","significand":"536870912","exponent":"-29"}}
```

Printed text guarantees an enclosure (expanding the displayed radius to cover
decimal rounding), not bit-exact round-tripping. For complex rectangles, see
[`apn_mojo.complex_ball`](complex_ball.md); for internal enclosure formulas, see
[Ball arithmetic](../architecture/balls.md).

<!-- api: ball -->
