# Quick reference

Everyday `apn_mojo` calls on one page. Import common types and unified math
functions from `apn_mojo`, and import single-family functions from subpackages
(`apn_mojo.integer`, `apn_mojo.float`, `apn_mojo.ball`, ...) when passing them
to `vmap` or `lift`.

## Setup and running

```text
# Install from Mojo Forge into your own Pixi project
pixi init my-project -c https://conda.modular.com/max -c https://forge.mojolang.org -c conda-forge
pixi add mojo apn_mojo
pixi run mojo run --Werror my_program.mojo

# Or run from a repository checkout
pixi install --locked                                         # install pinned Mojo 1.3.0
pixi run --locked mojo run -I src --Werror my_program.mojo    # run from a checkout
pixi run --locked example                                     # run the Integer tour
pixi run --locked -e docs docs-serve                          # preview docs locally
```

## Exact numbers (`Integer`, `Rational`, `ExactComplex`)

| Task | Call |
|---|---|
| Exact integer (never wraps) | `var n = Integer(2) ** 100` / `Integer("999999999999999999999")` |
| Exact fraction from string or pair | `Rational("0.1")` (`1/10`), `Rational(3, 4)`, `Integer(7) / 3` (`7/3`) |
| Quotient & remainder together | `div_rem_floor(a, b)`, `div_rem_trunc(a, b)`, `div_rem_euclid(a, b)` |
| Checked exact division | `div_exact(a, b)` (raises if remainder is nonzero) |
| Signed exact powers & roots | `pow_rational(2, -10)` (`1/1024`), `isqrt(n)`, `iroot_exact(n, 3)`, `root_exact(r, 2)` |
| Modular arithmetic & primes | `pow_mod(a, e, m)`, `inverse_mod(a, m)`, `is_prime(n)`, `factor(n)`, `primes_below(1000)` |
| Combinatorics | `factorial(50)`, `factorial2(9)`, `comb(100, 50)`, `comb(10, 3, repetition=True)` |
| Exact complex fractions | `var z = ExactComplex(Rational(1, 2), 3)`; `sqrt_exact(z)`; `z.to_complex(context=ctx)` |

## Arbitrary-precision `Float` and `Complex`

| Task | Call |
|---|---|
| Pick precision, rounding & traps | `var ctx = ArithmeticContext(format=FloatFormat(256), rounding=RoundingMode.nearest_even)` |
| Create Float from decimal text | `var x = Float("0.1", context=ctx)` (avoids `Float64` pre-rounding) |
| Create from native float | `Float(Float64(0.1))` (keeps the native float's stored binary value) |
| Rounded arithmetic & FMA | `add(a, b, context=ctx)`, `divide(a, b, context=ctx)`, `fma(a, b, c, context=ctx)` |
| Constants | `pi(context=ctx)`, `euler_e(context=ctx)`, `ln2(context=ctx)`, `euler_gamma(context=ctx)` |
| Elementary & special functions | `exp(x, context=ctx)`, `sin_cos(x, context=ctx)`, `gamma(x, context=ctx)`, `ndtri(p, context=ctx)`, `hyp2f1(a, b, c, x, context=ctx)` |
| [Log probabilities and entropy](../reference/float.md#log-probabilities-and-entropy) | `logaddexp(x, y)`, `log_expit(x)`, `logit(p)`, `xlogy(x, y)`, `entr(p)`, `kl_div(p, q)` |
| Complex with per-part precision | `var cctx = ComplexContext(real=ctx_r, imag=ctx_i)`; `var z = Complex("3-4j", context=cctx)` |
| Exact formatting & native export | `x.to_string(digits=50)`, `x.to_string(16)`, `x.to_native[DType.float64]()`, `x.to_rational_exact()` |

## Guaranteed interval bounds (`Ball`, `ComplexBall`)

| Task | Call |
|---|---|
| Measurement with uncertainty | `var x = Ball(3, Rational(1, 8))` (`[3 +/- 0.125]`) |
| Set midpoint precision | `var bctx = BallContext(128)`; `ball.sqrt(x, context=bctx)` |
| Compare intervals | `compare(a, b)` -> `BallOrder` (`less`, `equal`, `greater`, `overlap`, `undefined`) |
| Guaranteed predicates | `a.certainly_gt(b)`, `a.certainly_positive()`, `contains(a, v)`, `overlaps(a, b)` |
| Combine or certify to `Float` | `hull(a, b)`, `intersection(a, b)`, `to_float_if_certain(b, context=ctx)` |
| Complex rectangle & certification | `var z = ComplexBall(re_ball, im_ball)`; `to_complex_if_certain(z, context=cctx)` |
| [Certified root bracketing](../reference/calculus.md#bracket_root) | `calculus.bracket_root[f](1, 2, width_bits=32, max_evaluations=64)` |
| [Certified definite integrals](../reference/calculus.md#integrate) | `calculus.integrate[f, fourth](0, 1, abs_bits=40, max_evaluations=64)` |

## Batches, sparse batches, and masks

| Task | Call |
|---|---|
| Create dense batch | `Batch[Integer]([1, 2, 3])`, `Batch[Integer].from_native([1, 2, 3])`, `batch.zeros[Float]([2, 3], context=ctx)` |
| Exact ranges & joining | `batch.arange[Rational](0, 5, Rational(1, 2))`, `batch.linspace[Float](0, 1, 5, context=ctx)`, `batch.concatenate(...)`, `batch.stack(...)` |
| Reshape, slice & select | `xs.reshape([2, 3])`, `xs.transpose()`, `xs.at(0, 1)`, `xs[xs > 0]`, `batch.where(mask, a, b)` |
| Create & map sparse batch | `var sp = SparseBatch[Float].from_dense(xs, fill=Float(0))`; `exp(value=sp)`; `sparse_map[f](sp)` |
| Export native list | `xs.to_native[DType.float64]()` (flat row-major; save `xs.shape()` separately) |
| Control worker threads | `set_num_threads(4)`, `get_num_threads()` (or env `APN_MOJO_NUM_THREADS=4`) |

## Vectorization and reductions (`vmap`, `lift`, `sum`, `dot`)

| Task | Call |
|---|---|
| Elementwise built-in math | `sqrt(value=xs, context=ctx)` or `batch.sqrt(value=xs, context=ctx)` |
| Map custom scalar/slice function | `vmap[my_fn](in_axes=(0, None))(xs, param)` (use `apn_mojo.float.add`, not `apn_mojo.add`) |
| Custom reduce, scan, outer product | `var op = lift[integer.add](identity=Integer(0), associative=True)`; `op.reduce(xs, axis=0)`, `op.accumulate(xs)`, `op.outer(a, b)` |
| [Mean and variance](../reference/apn_mojo.md#mean-and-variance) | `mean(xs)`, `variance(xs, ddof=1)`, `var m, v = mean_variance(xs, axis=-1, keepdims=True)` |
| [Standard deviation, RMS and norm](../reference/apn_mojo.md#standard-deviation-rms-and-norm) | `stddev(xs, ddof=1, context=c)`, `rms(xs, context=c)`, `norm(xs, axis=1, context=c)` |
| [Sum log weights](../reference/apn_mojo.md#working-with-log-weights) | `logsumexp(xs, axis=-1, keepdims=True, context=c)` |
| Single-rounded sum & dot | `sum(xs, context=ctx)`, `dot(a, b, context=ctx)`, `vdot(z1, z2, context=cctx)` |
| Step-by-step rounded reductions | `sum_sequential(xs, context=ctx)`, `sum_tree(xs, context=ctx)`, `dot_sequential(a, b, context=ctx)` |
| Extrema & indices | `min(xs)`, `max(xs)`, `argmin(xs, axis=0)`, `argmax(xs, axis=0)` |

## Text, JSON, limits, and typed errors

| Task | Call |
|---|---|
| Save & restore exact JSON | `var s = x.to_json()`; `Float.from_json(s)` / `Batch[Float].from_json(s)` |
| Cap conversion resources | `var lim = ConversionLimits(max_input_bytes=4096, max_digits=500, max_values=100)` |
| Inspect typed conversion limit failure | `lim.convert(cb)` -> catches `ConversionError` (`failure.limit`, `failure.offset`, `failure.element`) |
| Pre-check reshape or broadcast | `shape_size(shape, expected=n)`, `broadcast_shape(a, b)` -> raises `ShapeError` (`failure.kind`) |
| Dict keys for floats/complex/balls | `FloatKey(x)`, `ComplexKey(z)`, `BallKey(b)` |

## Common gotchas

- **Native comparisons:** put the library value on the left (`x > native`), or wrap the native value (`Integer(native) < x`).
- **Masks in `if`:** a batch comparison returns a `Mask`; call `.any()` or `.all()` to get a `Bool`.
- **Slices are snapshots:** `var s = xs[1:3]; s += 1` does not modify `xs`. Assign through `xs[1:3] += 1` to update in place.
- **Shape rules:** `+` and `batch.*` broadcast length-1 vectors; `vmap` requires matching extents along mapped axes (pass a scalar with `in_axes=None` to share a value).
- **Root vs. family imports:** pass `apn_mojo.float.add` (single declaration) to `vmap`/`lift`, not the overloaded root `apn_mojo.add`.
