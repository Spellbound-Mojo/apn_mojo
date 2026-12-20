# Where sparse sine and cosine spend time

**Keep the two-pass sparse collector. Share the numerical work inside
the Float scalar kernel.** With 64 repeated nonzero entries this trial
reduced full sparse call time by 45–47%. Merely changing the spelling
of the two scalar calls gave no consistent improvement. The shared
kernel is a benchmark callback only. The staged package and the library
still use the original scalar function.

## Results on High-RAM Colab

Stable Mojo 1.3.0 (421b1046) on Linux x86-64 with `-O3` and floating-point
contraction disabled. Both VMs used one APN worker. The final driver
ran on four physical cores per VM, one at a time. Each case has 80
matched observations on AMD EPYC 7B12 and 240 on Intel Xeon at 2.20 GHz.
Each percentage is the median change in paired timings. Positive means
slower. The hosts are summarized separately.

| 64 repeated entries | AMD EPYC | Intel Xeon |
|---|---:|---:|
| Alternating vs grouped calls in one fixed loop | +1.77% | +0.94% |
| Call `sin_cos` vs a direct tuple in one loop | +0.01% | +0.37% |
| Call `sin_cos` vs the composition with one input conversion | −0.29% | +0.58% |
| Map `sin_cos` vs that composition, before collection | +0.44% | +0.28% |
| Map `sin_cos` vs that composition, including collection | +0.70% | −0.02% |
| Share the kernel, scalar loop | −50.78% | −48.28% |
| Share the kernel, including sparse collection | −47.31% | −45.04% |

For both builds, disassembly of the timed scalar loops showed the
same instruction sequence between timer calls for the
single-conversion composition and `float.sin_cos`, after normalizing
local branch addresses. Both call `_real_rounded` twice. A separate
AMD run before adding the shared kernel found a 1.45% cost for
alternating operations in the fixed loop (0.74% on varied inputs)
over 240 observations. The same control in the final driver showed a
small increase on both hosts. Call order can account for a small gap
without any sparse storage. These controls do not identify a specific
hardware cause.

### End-to-end sparse calls

The times below are medians for `sparse_map[float.sin_cos]` and
`sparse_map[_shared]`. The percentage uses matched observations,
so it can differ from the ratio of the two time columns.

| Stored inputs | AMD original → shared (µs) | Change | Intel original → shared (µs) | Change |
|---|---:|---:|---:|---:|
| Zero fill only | 0.357 → 0.370 | +2.08% | 0.579 → 0.593 | +2.16% |
| 2 | 4.794 → 2.901 | −39.37% | 7.034 → 4.354 | −37.90% |
| 64 repeated | 116.714 → 61.487 | −47.31% | 164.230 → 90.025 | −45.04% |
| 64 varied | 148.584 → 80.926 | −45.53% | 211.060 → 116.965 | −44.56% |
| 1,024 | 1,853.694 → 975.955 | −47.43% | 2,608.518 → 1,442.120 | −44.94% |
| 4,096 | 7,511.048 → 3,927.224 | −47.56% | 10,697.527 → 5,882.100 | −45.05% |
| 64, half negative zero | 63.101 → 36.644 | −41.94% | 89.800 → 52.863 | −41.25% |
| 4,096, all negative zero | 596.030 → 612.865 | +2.48% | 866.034 → 890.348 | +2.63% |

At 64 repeated entries, the middle half of matched time reductions
was 46.65–48.02% on AMD and 43.94–46.34% on Intel. Against two
independent root calls, the trial saved 46.59% and 44.45% respectively.
The zero-only workloads exercise the fallback. They include the extra
dispatch with no calculation to share.

## Controlled comparisons

The [original profile](PAIR_PROFILE.md) changed both the spelling of
the scalar calls and their order. The [expanded driver](profile_pairs.mojo)
keeps one APN worker, tuple storage, the sparse executor and the two-pass
collector. Each pair of timings runs in the same process, reversing order
on alternate runs.

- **Call order.** `grouped` and `alternating` pass two prebuilt lists
  of the same (input, operation) records to one compiled loop. One
  schedule runs all sines before all cosines. The other alternates.
  This control includes a runtime branch and creates no result tuples.
- **Scalar expression.** `interleaved` forms
  `(float.sin(v), float.cos(v))` in one loop. `scalar_pair` calls
  `float.sin_cos(v)` in that loop. `scalar_composed` calls the two
  public functions on one already adapted argument, matching the
  signature of `float.sin_cos`.
- **Sparse mapping.** The two callbacks run through the same `_map`
  specialization pattern, first stopping at the tuple buffer and then
  through the public `sparse_map` with both outputs fully collected.
  The runner separately times the Option B spelling `sin_cos(x)`.
- **Shared calculation.** The benchmark callback `_shared` replaces
  only the scalar evaluation. Its baseline for the full sparse call is
  `sparse_map[float.sin_cos](x)`. Both include the same output release,
  fill handling and pruning.

The [Float implementation](../../src/apn_mojo/float/elementary.mojo)
rounds the two results with separate calls to `_real_rounded`. On the
ordinary finite point path, [each call](../../src/apn_mojo/ball/_kernels.mojo)
computes `_kernel_sin_cos` and selects one of its two enclosures.
The trial passes both to the existing
[pair certification loop](../../src/apn_mojo/ball/_certified.mojo).
At each working precision it calls the kernel once. An output that
already rounds unambiguously is kept if the other needs more precision.

## Scope and reproduction

Follow the [Colab commands](PAIR_PROFILE.md#reproduce-on-high-ram-linux-colab)
with the updated driver and runner. Use `--combine` only for runs of
one binary on the same VM. The varied 64-entry case uses the exact
binary fractions `(2*i - 63) / 16` in increasing order. The repeated
case uses 0.3125. Both include one additional call on the zero fill.

The shared calculation is restricted to finite nonzero binary64
inputs with implicit context. Zeros, special values, other formats and
explicit contexts delegate to the original scalar function. The
driver checks both outputs against separate sine and cosine calls,
including signed zeros, independent fills, indices and values. Its
extra checks cover a value rounded to zero, a negative normal near
zero, a tiny argument, 0.5, a value near π/2 and a large argument of 2⁹⁰⁰.
A trapped fill and an explicit 87-bit context exercise the fallback.

The profiler passed AddressSanitizer on AMD. For the separate
[exponent check](check_pair_kernel.mojo), run the following in the
same environment.

```sh
pixi run --locked bash experiments/unified_math/profile_pairs.sh --check-kernel
```

Both outputs matched the scalar results in representation on 8,184
normal inputs. This covers both signs and the smallest and largest
significands of every normal binary64 exponent. APN's
[`FloatFormat.binary64()`](../../src/apn_mojo/float/context.mojo)
has no subnormal values. The check verifies the conversion of the
smallest and largest positive native subnormals separately. Agreement
with the existing scalar functions is a regression check. They use the
same underlying trigonometric kernel.

## Before integration

Keep the scalar function as the only entry point for this optimization.
Retain the existing zero and tiny-argument shortcuts. Generalizing the
pair certification loop needs care with traps and budget diagnostics.
The existing sine call can raise before cosine starts, whereas the
complex pair driver waits for both parts to certify. Check that order,
precision retries, rounding modes and exact operands before broadening
the trial. Dense and threaded throughput and macOS ARM64 remain untested.
