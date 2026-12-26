# Arbitrary-precision numbers for Mojo

<div class="hero" markdown="1">

APN Mojo brings arbitrary-precision arithmetic and multidimensional array
programming together in one pure Mojo library. Work with exact integers and
fractions, binary floats and complex numbers at any precision, interval
arithmetic with guaranteed bounds, and dense or sparse batches—with no runtime
dependency on GMP, MPFR, MPC, or Python.

APN Mojo 1.0.3 targets stable **Mojo 1.3.0** on Linux (x86-64 and ARM64) and
Apple Silicon macOS. See [Installation](start/installation.md) to get set up in
a few minutes.

<div class="hero-actions" markdown="1">
[Get started](start/installation.md){ .button .primary }
[Quick reference](guides/quick-reference.md){ .button }
[Tutorials](tutorial/index.md){ .button }
[API reference](reference/index.md){ .button }
</div>

</div>

<div class="cards" markdown="1">
<div class="card" markdown="1">
[Integers](tutorial/integers.md)

Exact whole numbers of any size, with bit operations, integer roots, modular
arithmetic, primality tests, factorization, and combinatorics.
</div>
<div class="card" markdown="1">
[Rationals](tutorial/rationals.md)

Exact fractions kept in lowest terms, including lossless decimal parsing like
`Rational("0.1")`.
</div>
<div class="card" markdown="1">
[Floats](tutorial/floats.md)

Pick any binary precision, exponent range, rounding mode, and traps. Every
operation rounds its exact answer once.
</div>
<div class="card" markdown="1">
[Complex numbers](tutorial/complex.md)

Exact Gaussian rationals (`ExactComplex`) or independently rounded `Complex`
floats with full elementary functions.
</div>
<div class="card" markdown="1">
[Ball intervals](tutorial/balls.md)

Carry real intervals (`Ball`) or complex rectangles (`ComplexBall`) through
calculations with guaranteed error bounds.
</div>
<div class="card" markdown="1">
[Batches, vmap & lift](tutorial/batches.md)

Dense and sparse multidimensional arrays, boolean masks, custom `vmap`
mappings, `lift` folds, and single-rounded `sum` and `dot`.
</div>
</div>

## First program

After [installing `apn_mojo`](start/installation.md) (via Mojo Forge or a
local checkout), try `quickstart.mojo`:

```sh
pixi run --locked mojo run -I src docs/examples/quickstart.mojo
```

<!-- example: docs/examples/quickstart.mojo -->

The integers and fractions stay completely exact as they grow. The `Float`
calculation uses 256 bits of precision, so `sqrt(2)` returns the correctly
rounded 256-bit value.

**Tip:** Pass decimals as strings so they aren't rounded through a native
64-bit float first. `Rational("0.1")` stays exact `1/10`, and `Float("0.1")`
rounds `1/10` directly to your format—whereas `Float(Float64(0.1))` starts from
the binary64 approximation already in memory.

## Number families

| Family | What it stores | Rounding guarantee |
|---|---|---|
| [`Integer`](reference/integer.md) | Signed whole numbers | Exact (within storage limits) |
| [`Rational`](reference/rational.md) | Reduced fractions | Exact (within storage limits) |
| [`ExactComplex`](reference/exact_complex.md) | Real and imaginary `Rational` | Exact (within storage limits) |
| [`Float`](reference/float.md) | Binary float with your precision and exponent range | Rounded once per operation |
| [`Complex`](reference/complex.md) | Real and imaginary `Float` | Rounded once per component |
| [`Ball`](reference/ball.md) | Real interval `[m +/- r]` | Bounds include input uncertainty and rounding |
| [`ComplexBall`](reference/complex_ball.md) | Complex rectangle of two `Ball`s | Each part encloses all possible results |

Mixing exact types stays exact (`Integer + Rational` returns `Rational`;
`Integer(7) / 3` returns `7/3`). Mixing with `Float` rounds once. Root
functions like `add` and `sqrt` accept a `context=` whenever the output family
uses one.

## Batches, mapping, and reductions

`Batch[T]` and `SparseBatch[T]` store `Integer`, `Rational`, `Float`,
`Complex`, `Ball`, or `ComplexBall` arrays. Copies and slices have value
semantics, so updating one never mutates another.

<!-- example: docs/examples/batch_quickstart.mojo -->

- Use root functions (`sqrt`, `exp`, `add`, ...) or `batch.*` for elementwise
  math on scalars, dense batches, and sparse batches.
- Use [`vmap[f]`](reference/batch.md#vmap) to map your own scalar or slice
  functions across axes, and [`lift[f]`](reference/apn_mojo.md#lift) to build
  custom reductions, running scans, and outer products.
- Use [`sum`](reference/apn_mojo.md#float-sum), [`dot`](reference/apn_mojo.md#float-dot),
  and [`vdot`](reference/apn_mojo.md#complex-dot-products) for exact
  intermediates rounded only once.
- Large operations automatically scale across CPU threads (configure with
  [`set_num_threads`](reference/batch.md#threads)).

`ExactComplex` is scalar-only; convert to `Complex` or `ComplexBall` before
putting values in a batch.

## Where to go next

| I want to… | Read |
|---|---|
| Install Pixi and run my first program | [Installation](start/installation.md) |
| Look up common calls on one page | [Quick reference](guides/quick-reference.md) |
| Follow step-by-step hands-on lessons | [Tutorials (1–10)](tutorial/index.md) |
| Pick working precision and certify printed digits | [Precision and accuracy](guides/precision.md) |
| Work with dense/sparse batches and masks | [Batches and selections](tutorial/batches.md) |
| Map custom functions or build folds | [Vectorization with vmap and lift](tutorial/vectorization.md) |
| Control worker threads or export native lists | [Threads](reference/batch.md#threads) · [Native values](reference/batch.md#native-values) |
| Handle errors and inspect typed failures | [Errors and recovery](tutorial/errors.md) |
| Save values losslessly as text or JSON | [Text and JSON](tutorial/conversion.md) |
| Look up any type, method, or function | [API reference](reference/index.md) |
| Enclose a real root or definite integral | [Certified calculus tutorial](tutorial/calculus.md) · [API reference](reference/calculus.md) |
| Browse all runnable examples | [Example gallery](examples/index.md) |
| Check platform limits or fix an error | [Support and limitations](guides/status.md) · [Troubleshooting](guides/troubleshooting.md) |
| Read about internal algorithms and benchmarks | [Architecture](architecture/overview.md) |
