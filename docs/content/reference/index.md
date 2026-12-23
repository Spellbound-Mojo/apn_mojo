# API reference

Look up any type, method, or function in APN Mojo here. Each package page puts
the practical summary, operators, and runnable examples first, followed by its
core types and task-grouped function tables.

## Packages at a glance

| Package | What it covers |
|---|---|
| [`apn_mojo`](apn_mojo.md) | Everyday root imports, family-dispatching math, reductions, `lift`, `axpy`, and thread controls |
| [`apn_mojo.integer`](integer.md) | `Integer`, division conventions, roots, modular arithmetic, primality, factorization, and combinatorics |
| [`apn_mojo.rational`](rational.md) | `Rational` exact fractions, signed powers, and rational GCD/LCM/roots |
| [`apn_mojo.float`](float.md) | `Float`, `FloatFormat`, `ArithmeticContext`, `RoundingMode`, constants, elementary and special functions |
| [`apn_mojo.complex`](complex.md) | `Complex`, `ComplexContext`, component-wise rounded arithmetic, and complex elementary functions |
| [`apn_mojo.exact_complex`](exact_complex.md) | `ExactComplex` (Gaussian rationals), exact arithmetic, and rational square roots |
| [`apn_mojo.ball`](ball.md) | `Ball`, `BallContext`, `BallOrder`, interval enclosures, set operations, and significance helpers |
| [`apn_mojo.complex_ball`](complex_ball.md) | `ComplexBall` rectangular enclosures, branch cuts, and certified conversion |
| [`apn_mojo.calculus`](calculus.md) | Certified real roots and integrals, exact brackets, uniqueness and evaluation limits |
| [`apn_mojo.batch`](batch.md) | `Batch`, `SparseBatch`, `Mask`, `SparseMask`, `vmap`, `sparse_map`, and NumPy-style array functions |
| [`apn_mojo.common`](conversion.md) | `ConversionLimits`, typed `ConversionError` and `ShapeError`, and representation keys (`FloatKey`, `ComplexKey`, `BallKey`) |

## Root imports vs. family packages

For everyday code, import directly from `apn_mojo`:

```text
from apn_mojo import Integer, Rational, Float, FloatFormat, ArithmeticContext, Batch, sqrt, sum
```

Root functions like `apn_mojo.add` and `apn_mojo.sin` pick the right
implementation automatically for scalars, dense batches, and sparse batches.

When passing a function at compile time to **`vmap`** or **`lift`**, import the
single-family version instead—such as `apn_mojo.float.add` or
`apn_mojo.integer.gcd`. Root dispatchers are overloaded across families, so Mojo
cannot bind them as a single compile-time function parameter.

## Reading signatures

To keep the reference easy to scan, compiler-internal trait bounds and
disambiguation helpers are hidden, and overloaded internal argument adapters are
shown using short readable names:

| Shorthand | What you can pass |
|---|---|
| `IntLike` | `Integer`, native integer (up to 64 bits), or integer literal |
| `FloatLike` | `Float`, `Integer`, `Rational`, native integer, integer literal, or typed native float |
| `ComplexLike` | `Complex`, `Float`, `Integer`, `Rational`, or typed native number |
| `BallLike` | `Ball`, `Float`, `Integer`, or `Rational` |
| `BatchLike` | Dense `Batch[T]` or `SparseBatch[T]` (where supported) |
| `Axis` | A single `Int` axis or a `List[Int]` of axes (negative axes count from the end) |
| `Shape` | A single `Int` length or a `List[Int]` of dimensions |
| `Context` | `ArithmeticContext`, `ComplexContext`, or `BallContext` matching the element family |

Other signature conventions:

- **`[...]`** holds compile-time parameters (for example, `to_native[DType.float64]()` or `zeros[Integer]([2, 3])`).
- **`*`** marks the start of keyword-only arguments (such as `context=` and `limits=`).
- **`context=...`** means you can pass a context for a supported numeric
  family. Omit the keyword to use the default behavior. For example,
  `lambertw(x, k=-1)` selects the lower real branch without changing precision.
- **`*(+N overloads)*`** in a method table means the method accepts multiple input forms; expand the collapsed **All overloaded signatures** drawer beneath the type to see every variant.

## Guarantees across the library

- **Exactness stays exact.** `Integer`, `Rational`, and `ExactComplex` never
  silently wrap or round.
- **Single rounding.** Every `Float` and `Complex` operation rounds its exact
  mathematical answer once to the target format.
- **Guaranteed enclosures.** Every `Ball` and `ComplexBall` operation contains
  all possible answers for the input intervals, returning an indeterminate ball
  when part of the input falls outside the domain.
- **Transactional updates.** Operations marked `raises` check errors before
  mutating destination variables or batches—a failed update leaves your data
  unchanged.

See [Support and limitations](../guides/status.md) for platform boundaries and
the [Quick reference](../guides/quick-reference.md) for a one-page cheat sheet.
