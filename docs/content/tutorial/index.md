# Tutorials

These ten hands-on tutorials walk through APN Mojo from exact whole numbers
and fractions to arbitrary-precision floats, complex numbers, guaranteed
interval bounds, multidimensional batches, `vmap`/`lift` vectorization, error
recovery, text/JSON interchange, and certified root finding and integration.

Every tutorial uses complete, compiled Mojo programs from `docs/examples/` with
verified output.

## Before you start

Make sure your checkout and Pixi environment are ready (see
[Installation](../start/installation.md)):

```sh
pixi install --locked
pixi run --locked mojo run -I src --Werror docs/examples/first_integer.mojo
```

Run any example from the repository root with
`pixi run --locked mojo run -I src docs/examples/<name>.mojo`.

## Pick a learning path

- **Need exact arithmetic only (combinatorics, finance, symbolic math)?**
  Start with **1. Integer values** → **2. Exact fractions** → **8. Errors and recovery** → **9. Text and JSON**.
- **Need high-precision numerical computing, guaranteed error bounds, or certified calculus?**
  Read **3. Floats of any precision** → **4. Complex numbers** → **5. Calculations with bounds** → **10. Certified roots and integrals**, then read the [Precision and accuracy guide](../guides/precision.md).
- **Working on arrays, sparse data, or custom parallel kernels?**
  Jump to **6. Batches and selections** → **7. Vectorization with vmap and lift**.

## All tutorials

| Lesson | What you will learn |
|---|---|
| [1. Integer values](integers.md) | Arbitrary-size integers, copy semantics, floor/trunc/Euclid division, signed bits, and native conversion |
| [2. Exact fractions](rationals.md) | `Rational` arithmetic, exact decimal input (`"0.1"`), rational batches, weighted totals, and JSON |
| [3. Floats of any precision](floats.md) | `FloatFormat`, `ArithmeticContext`, single rounding, constants, elementary & special functions, and formatting |
| [4. Complex numbers](complex.md) | `Complex` with independent component formats, branch cuts, elementary functions, and exact `ExactComplex` |
| [5. Calculations with bounds](balls.md) | `Ball` and `ComplexBall` enclosures, interval comparisons, why bounds widen, and `to_float_if_certain` |
| [6. Batches and selections](batches.md) | Dense `Batch[T]`, `SparseBatch[T]`, slicing snapshots, masks, NumPy-style functions, native output, and threads |
| [7. Vectorization with vmap and lift](vectorization.md) | Mapping custom scalar/slice functions with `vmap`, building folds and outer products with `lift`, and shape rules |
| [8. Errors and recovery](errors.md) | Reading error remedies, transactional updates, and catching typed `ConversionError` and `ShapeError` |
| [9. Text and JSON](conversion.md) | Strict text parsing options, lossless versioned JSON, and resource-bounded `ConversionLimits` |
| [10. Certified roots and integrals](calculus.md) | Certified root brackets (bisection & interval Newton) and definite integrals with `apn_mojo.calculus` |

**Start here:** [1. Integer values](integers.md) — or keep the
[Quick reference](../guides/quick-reference.md) open alongside while coding.
