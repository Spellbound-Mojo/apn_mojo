# APN Mojo

Arbitrary-precision arithmetic and multidimensional array programming in one
pure Mojo library. Work with exact integers and fractions, binary floats and
complex numbers at any precision, interval arithmetic with guaranteed bounds,
and dense or sparse batches—without depending on GMP, MPFR, MPC, or Python at
runtime.

Write a scalar function once, then map it across arrays with `vmap` or build
reductions, running scans, and outer products with `lift`.

![Mojo 1.3.0](https://img.shields.io/badge/Mojo-1.3.0-orange)
![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20macOS-blue)

**APN Mojo 1.0.3** targets **Mojo 1.3.0** on Linux (x86-64 and ARM64) and
Apple Silicon macOS.

## Quick start

### Install with Pixi (Mojo Forge)

`apn_mojo` is distributed on [Mojo Forge](https://forge.mojolang.org)
(`https://prefix.dev/channels/mojo-forge`). Create a new
[Pixi](https://pixi.sh/) project with the Modular, Mojo Forge, and conda-forge
channels and add `mojo` and `apn_mojo`:

```sh
pixi init my-project \
  -c https://conda.modular.com/max \
  -c https://forge.mojolang.org \
  -c conda-forge
cd my-project
pixi add mojo apn_mojo
```

In an existing `pixi.toml`, add `"https://forge.mojolang.org"` to `channels`
and run `pixi add apn_mojo`. Then run your program directly (no `-I` flag
needed):

```sh
pixi run mojo run --Werror my_program.mojo
```

Try an exact calculation well past 64-bit integer limits:

```mojo
from apn_mojo import Integer


def main() raises:
    var value = Integer(2) ** 100
    var saved = value
    value += 1
    print("2 ** 100:", saved)
    print("plus one:", value)
    print("unchanged copy:", saved == Integer(2) ** 100)
```

```text
2 ** 100: 1267650600228229401496703205376
plus one: 1267650600228229401496703205377
unchanged copy: True
```

Updating `value` leaves `saved` untouched—every value and slice in APN Mojo has
value semantics.

### Run from a checkout

To run the bundled examples or contribute, clone the repo and pass `-I src`:

```sh
git clone https://github.com/Spellbound-Mojo/apn_mojo.git
cd apn_mojo
pixi install --locked
pixi run --locked mojo run -I src --Werror docs/examples/first_integer.mojo
```

Next, try `pixi run --locked example` for a full `Integer` tour, or
[quickstart.mojo](docs/examples/quickstart.mojo) for fractions, floats, and
complex numbers.

## Pick a number type

| Type | Best for |
|---|---|
| [`Integer`](docs/content/tutorial/integers.md) | Exact whole numbers of any size, plus bit ops, roots, primes, factorization, and combinatorics. |
| [`Rational`](docs/content/tutorial/rationals.md) | Exact fractions and decimals like `Rational("0.1")` that never round. |
| [`Float`](docs/content/tutorial/floats.md) | Binary floating-point math with your choice of precision, exponent bounds, rounding mode, and traps. |
| [`ExactComplex`](docs/content/tutorial/complex.md#keep-complex-fractions-exact) | Exact complex fractions (Gaussian rationals) and exact square roots. |
| [`Complex`](docs/content/tutorial/complex.md) | Complex floats with independent real/imaginary precision and elementary functions. |
| [`Ball`](docs/content/tutorial/balls.md) | Real intervals `[m +/- r]` that carry guaranteed error bounds through every operation. |
| [`ComplexBall`](docs/content/tutorial/balls.md#rectangles-in-the-complex-plane) | Complex rectangles carrying guaranteed bounds through complex arithmetic and branch cuts. |

Exact types stay exact: `Integer(7) / 3` returns the `Rational` `7/3`, while
`Integer(7) // 3` returns `2`. Numerical functions include constants (`pi`,
`euler_e`, `ln2`, `euler_gamma`, `catalan`), elementary functions, and
`scipy.special`-named special functions (`gamma`, `beta`, `erf`, `ndtr`,
`ndtri`, `zeta`, `lambertw`, `gammainc`, `hyp1f1`, `hyp2f1`, and more).

### Precision, rounding, and bounds

- **Single rounding per call:** Configure bit precision and exponent bounds
  with `FloatFormat`, and add rounding modes or traps with `ArithmeticContext`
  (or `ComplexContext` for separate real/imaginary settings). `sum` and `dot`
  keep intermediates exact and round only the final answer; use
  `sum_sequential` or `sum_tree` when you want step-by-step rounding.
- **Avoid `Float64` pre-rounding:** Pass decimals as strings so they don't lose
  digits before reaching APN Mojo. `Rational("0.1")` is exact `1/10` and
  `Float("0.1")` rounds `1/10` directly to your format, whereas
  `Float(Float64(0.1))` starts from the 53-bit binary approximation.
- **Guaranteed intervals & certified calculus:** `Ball` tracks both input
  uncertainty and rounding error in `[m - r, m + r]`, returning an indeterminate
  ball if an interval crosses a domain pole or undefined point. Use
  [`apn_mojo.calculus`](docs/content/reference/calculus.md) (`bracket_root` and
  `integrate`) for certified root brackets and definite integrals. See
  [Precision and accuracy](docs/content/guides/precision.md) for choosing bit
  widths and certifying displayed digits.

## Batches, sparse arrays, and vectorization

`Batch[T]` and `SparseBatch[T]` hold multidimensional arrays of `Integer`,
`Rational`, `Float`, `Complex`, `Ball`, or `ComplexBall` values. Root math
functions like `sqrt(value=xs, context=ctx)` work seamlessly across scalars,
dense batches, and sparse batches, preserving shape and storage:

```mojo
from apn_mojo import ArithmeticContext, Batch, FloatFormat, Integer, batch, sqrt


def main() raises:
    var values = Batch[Integer]([1, 4, 9, 16])
    var context = ArithmeticContext(format=FloatFormat(256))
    var roots = sqrt(value=values, context=context)
    print("roots:", roots)
    print("sum:", batch.sum(roots, context=context))
```

Run [batch_quickstart.mojo](docs/examples/batch_quickstart.mojo):

```sh
pixi run --locked mojo run -I src --Werror docs/examples/batch_quickstart.mojo
```

```text
roots: [1.0, 2.0, 3.0, 4.0]
sum: 10.0
```

- **Value semantics & broadcasting:** Copies and slices stay independent when
  you mutate the original; assign through `values[mask]` or `values[1:3]` to
  update in place. Operators and elementwise `batch.*` calls broadcast trailing
  dimensions (including length-1 vectors).
- **`vmap` and `lift`:** Map your own pure scalar or slice functions with
  `vmap[f]`, or turn any binary function into `reduce`, `accumulate`, `outer`,
  and a broadcasting call with `lift[f]`. Pass single-family functions like
  `apn_mojo.float.sqrt` rather than overloaded root dispatchers.
- **Multithreading & native export:** Large operations automatically use a
  POSIX thread pool with identical numerical results (`set_num_threads` or
  `APN_MOJO_NUM_THREADS`). Export flat row-major lists with
  `values.to_native[DType.float64]()` (keeping `values.shape()` separately).
- **Numax interoperability.** The [optional Numax adapter](interop/numax/README.md)
  copies a dense batch into a Numax tensor with the same shape. It has its
  own Pixi environment, so installing APN alone doesn't pull in MAX.
- **Lossless JSON & safety limits:** Save scalars and `Integer`/`Rational`/`Float`/`Complex`
  batches to versioned JSON without losing digits, and pass `ConversionLimits`
  to cap input size, digits, value counts, and allocations.

## Documentation

Read the full documentation at
[spellbound-mojo.github.io/apn_mojo](https://spellbound-mojo.github.io/apn_mojo/),
or browse it locally:

```sh
pixi run --locked -e docs docs-serve
```

| Page | What it covers |
|---|---|
| [Installation](docs/content/start/installation.md) | Pixi setup, running programs, tests, and examples |
| [Quick reference](docs/content/guides/quick-reference.md) | One-page cheat sheet of everyday calls, contexts, batches, and gotchas |
| [Tutorials (1–10)](docs/content/tutorial/index.md) | Hands-on walkthroughs for every number type, batches, `vmap`/`lift`, errors, JSON, and certified calculus |
| [Precision and accuracy](docs/content/guides/precision.md) | Choosing bit widths, avoiding cancellation, and certifying decimal digits |
| [API reference](docs/content/reference/index.md) | Find packages, types, and functions by task |
| [Example gallery](docs/content/examples/index.md) | Complete `.mojo` programs verified by `pixi run --locked docs-test` |
| [Support and limitations](docs/content/guides/status.md) | Supported platforms, family boundaries, and troubleshooting |
| [Architecture](docs/content/architecture/overview.md) | Internal algorithms, rounding proofs, storage, and benchmarks |

## Development

```sh
pixi run --locked test --timeout 1500            # functional tests (one suite at a time)
pixi run --locked test --suite ball              # run a single suite
pixi run --locked docs-test                      # compile and verify every documentation example
pixi run --locked docs-docstring-test            # compile and verify every docstring Examples: snippet
pixi run --locked -e docs docs-check             # strict MkDocs build + link and search audit
```

Keep Mojo compilations sequential to stay within compiler memory budgets. See
the [development guide](docs/content/contributing/development.md) and
[documentation guide](docs/content/contributing/documentation.md) for details.

## License

APN Mojo is distributed under the [Apache License 2.0](LICENSE).
