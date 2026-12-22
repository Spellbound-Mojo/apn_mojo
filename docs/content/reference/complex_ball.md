# apn_mojo.complex_ball

Guaranteed rectangular enclosures in the complex plane. A `ComplexBall` pairs a
real [`Ball`](ball.md) and an imaginary `Ball`, enclosing every possible complex
result across both input rectangles.

See [Rectangles in the complex plane](../tutorial/balls.md#rectangles-in-the-complex-plane)
for a runnable example and
[Ball arithmetic](../architecture/balls.md#complex-balls) for implementation
details.

```text
from apn_mojo import ComplexBall, Ball, BallContext
from apn_mojo import complex_ball
```

## Quick lookup

| What you want to do | Use |
|---|---|
| **Create & inspect complex rectangles** | [`ComplexBall`](#ComplexBall) (`real`, `imag`, `is_finite`, `is_indeterminate`, `to_json`) |
| **Certify conversion to `Complex`** | [`to_complex_if_certain`](#to_complex_if_certain) |
| **Set & containment tests** | [`contains`](#contains), [`contains_zero`](#contains_zero), [`overlaps`](#overlaps), [`hull`](#hull), [`intersection`](#intersection) |
| **Arithmetic, modulus & argument** | `+`, `-`, `*`, `/`, [`add`](#add), [`subtract`](#subtract), [`multiply`](#multiply), [`divide`](#divide), [`abs`](#abs), [`angle`](#angle), [`pow_int`](#pow_int), [`conjugate`](#conjugate) |
| **Complex elementary functions** | [`exp`](#exp), [`log`](#log), [`sqrt`](#sqrt), [`pow`](#pow), [`sin`](#sin), [`cos`](#cos), [`tan`](#tan), [`sinh`](#sinh), [`cosh`](#cosh) ([full table](#api-elementary-functions)) |

## Values, arithmetic & branch cuts

- Construct with `ComplexBall(real, imag)` (imaginary part defaults to `0`), or
  convert from `Complex` or `ExactComplex` (optionally rounding to `precision=p`
  with an enclosing radius). There is no implicit conversion into `ComplexBall`.
- `+`, `-`, `*`, `/` and named `add`, `subtract`, `multiply`, `divide` (with
  `BallContext`) enclose every point; dividing by a rectangle containing `0`
  gives an indeterminate result. `abs` and `angle` return real `Ball`s.
- Elementary functions use principal branches with counter-clockwise continuity
  on branch cuts (matching [Complex](complex.md#elementary-functions)). A
  rectangle crossing a cut spans both sides (e.g. `log` across the negative real
  axis spans $[-\pi, \pi]$ in its imaginary part), and a rectangle containing a
  singularity (`0` for `log`, $\pm 1$ for `atanh`, $\pm i$ for `atan`, poles of
  `tan`) becomes indeterminate.
- `to_complex_if_certain(ball, context=c)` succeeds only when every point in the
  rectangle rounds to the same `Complex` value.

## Text, hashing and batches

Text prints as `ComplexBall(real, imag)`. Scalar JSON uses a version-1 record
with two full `Ball` records (`real` and `imag`), preserving exact stored
representations. `same_representation` compares stored fields, and `stable_hash`
returns the APNH-64 hash (tag 7).

`Batch[ComplexBall]` supports views, masks, NumPy-style elementwise functions,
`cumsum`, `cumprod`, `vmap`, and `lift` (forwarding `BallContext`). Arithmetic
operators and batch JSON are not available for `ComplexBall` batches.

<!-- api: complex_ball -->
