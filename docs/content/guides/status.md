# Support and limitations

## Supported platforms

APN Mojo 1.0.3 targets stable **Mojo 1.3.0** on **Linux (x86-64 and ARM64)**
and **Apple Silicon macOS**.

All runtime arithmetic is pure Mojo with no GMP, MPFR, MPC, or Python
dependency. Multithreaded batch operations use POSIX threads on Linux and macOS.
See [Installation](../start/installation.md) for setup and
[Verification](../architecture/verification.md) for how results are tested.

## Known boundaries

| Area | Current behavior |
|---|---|
| Number families | `Integer`, `Rational`, and `ExactComplex` stay exact; `Float` and `Complex` round once per operation; `Ball` and `ComplexBall` carry guaranteed interval bounds (all within memory limits). |
| Float formats | Custom precision, exponent bounds, 5 rounding modes, and optional traps. Formats have no subnormals (native float export still produces native subnormals). |
| Batches | `Batch[T]` and `SparseBatch[T]` support `Integer`, `Rational`, `Float`, `Complex`, `Ball`, and `ComplexBall`. `Ball` and `ComplexBall` batches support `batch.*`, `vmap`, `lift`, `cumsum`, `cumprod` (plus `min`/`max` for real `Ball`), but not arithmetic operators or batch JSON. `ExactComplex` is scalar-only. |
| Shapes & broadcasting | Rank and shape are runtime properties. Operators, `batch.*`, and direct `lift` calls broadcast trailing dimensions (including length-1 vectors). `vmap` requires matching mapped extents. Masks require exact matching shapes. |
| `vmap` & `lift` | Pass single-family functions like `apn_mojo.float.add` (not overloaded root dispatchers like `apn_mojo.add`). See [batch limits](../reference/batch.md#pinned-compiler-limits). |
| Interval comparison | `Ball` intentionally omits `<` and `==`. Use `compare`, `contains`, `overlaps`, or `certainly_*` predicates. |
| Certified calculus | [`apn_mojo.calculus`](../reference/calculus.md) provides certified real root bracketing (`bracket_root`) and definite integration (`integrate`) over exact `Rational` endpoints using `Ball` callbacks; callers remain responsible for continuity, derivative bounds, and analyticity proofs. |
| Division & powers | `Integer / Integer` returns `Rational`; `Integer ** n` requires `n >= 0` (use `pow_rational` for negative exponents). Use `div_rem_floor`, `div_rem_trunc`, or `div_rem_euclid` (standard `divmod` isn't supported). |
| Fixed variable types | Variables keep their type (`integer /= 2` can't turn an `Integer` into a `Rational`). |
| Native inputs & comparisons | Native integer constructors accept up to 64 bits; use integer literals or strings for wider values. Put library values on the left when comparing with typed native numbers (`value > native`). |
| Primality | `is_prime` is deterministic below $2^{64}$ and uses Baillie–PSW (probable-prime) above that. |
| JSON & serialization | Versioned JSON for `Integer`, `Rational`, `Float`, and `Complex` scalars and batches, plus scalar JSON for `ExactComplex`, `Ball`, and `ComplexBall`. No ball-batch JSON or raw binary ABI. |
| Native export | `Batch.to_native[dtype]()` exports a flat row-major list (rounding floats once; requiring exact integers). `Ball` export keeps midpoints only; extract `real`/`imag` on `Complex` first. See [Native values](../reference/batch.md#native-values). |
| Threads | `set_num_threads` sets the process-wide pool size (caller included); `APN_MOJO_NUM_THREADS` sets the default. Short runs and some signatures stay serial. See [Threads](../reference/batch.md#threads). |
| Conversion limits | `ConversionLimits` bounds one parse/format call, not later arithmetic, retained buffers, or wall-clock time. |
| GPU & concurrency | No GPU execution, and don't mutate one shared value concurrently across threads. |
| Physical OOM | Checked size limits catch many oversized requests, but exhausting physical RAM can still terminate the process. |
| Cryptography | Arithmetic and hashes are **not** constant-time or side-channel resistant. |

## Reference mismatches

Benchmarks check results against GMP, MPFR, MPC, Arb, and mpmath before timing.
If you spot a disagreement, double-check the inputs, output format, and rounding
mode first—then see [Troubleshooting](troubleshooting.md) or file a minimal
reproduction via [Try and review the API](review.md).
