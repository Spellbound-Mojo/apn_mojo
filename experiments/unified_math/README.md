# Unified math namespace experiment

This compares the existing public API at `b700110` with a temporary package in
`build/unified`. The first trial only appends overloads to
`common/functions.mojo`. The second trial also moves three scalar helpers.
Both spellings of each batch call reach the same implementation in
`batch/functions.mojo`. Existing scalar signatures and batch constructors
remain unchanged.

With the staged package the same expression works on Float scalars and on
broadcastable Float batches of different ranks.

```mojo
from apn_mojo import sin, cos, exp

var result = sin(xs) * cos(ys) + exp(zs)
```

## What the compiler accepted

1. Re-exporting two same-named functions from different modules gives an
   ambiguous import. The overloads need a common owner.
2. A plain `values: Batch[T]` overload allowed scalar `reciprocal` calls to
   resolve to batches through implicit rank-zero construction. In particular,
   `reciprocal(Float(...))` and `reciprocal(Integer(3), context=c)` no longer
   matched the expected Float results in the existing tests.
3. Constrain the actual operand to `V: _BatchShape` and require
   `where V == Batch[V.Element]`. Under that equality a typed `rebind` gives
   the compiler the concrete parameter it needs for the existing batch call.
   Multiple mapped operands instead use a disjunction of the existing
   `_Batched` predicates. A context, branch number or repetition flag cannot
   activate the batch overload.

The staging script checks coverage against the reviewed export inventory and
checks every staged Mojo file against the baseline. It adds 77 forwarding
overloads for 68 names, with no loop, array allocation, numerical operation,
broadcast plan or scheduling code in those overloads. `batch.where` is a
mask operation with no matching root scalar operation. It stays in `batch`,
as do constructors, joins and axis reductions. Family declarations remain
available for explicit mapping, including `vmap[float.sin]`.

## Reproduce on Linux Colab

Run from the repository root on a High-RAM CPU instance with Pixi installed.
The checks and measurements use the locked Mojo 1.3.0 toolchain and a 12 GB
address-space limit per compiler. Run the benchmarks on an otherwise idle VM.

```sh
pixi run --locked bash experiments/unified_math/check.sh
pixi run --locked bash experiments/unified_math/bench.sh
```

Append `--decoupled` to either command to use the second layout. The first
trial adds a circular import because `batch/functions.mojo` already uses
the root `zeta` and `comb` adapters. The second trial moves the Float and
Ball Riemann zeta forms and the combination-with-repetition helper into
`common/_adapters.mojo`. Both public modules then depend on this lower layer.
The batch mapper and numerical kernels are identical in both trials.

The check compiles three intentionally invalid calls, then runs five focused
tests and copies of three existing suites with 189 batch call sites redirected
to the root namespace. Scalar reference calls remain unchanged. Use
`-I build/unified` instead of `-I src` to try the candidate in a separate
Mojo program after staging.

The benchmark changes only the package include path and the `ops` import.
It builds in A B B A A B order and measures the last two executables on one
pinned logical CPU, with one APN worker, four discarded warm-up pairs and 60
measured pairs in alternating order. Each executable reports integer
nanoseconds per call and a checksum. The checksum guards the workload. The
functional tests check numerical results independently.

## Limits of the experiment

The signature reader is specific to this checkout. It tests dispatch using
the existing lifted operations. It does not implement a production catalog
or automatically vectorize arbitrary user functions. The staging script
leaves existing keyword names intact, including `value` for scalar sine and
`values` for batch sine.

A production version should generate both public signatures from one scalar
contract. Put the two public entry points above the shared mapping machinery.
Keep the dependency direction of the second trial. Review keyword conventions,
the public export inventory and the generated API documentation as part of that
switch. Benchmark results apply to the pinned CPU and sampled inputs only.

## Results on Colab

Linux x86-64 with stable Mojo 1.3.0 (421b1046). Each trial ran its own
baseline. Changes compare medians of nanoseconds per call. Negative values
mean less time per call. The last two columns give absolute times for the
second trial.

| Workload | First trial | Without the cycle | Baseline ns | Unified ns |
|---|---:|---:|---:|---:|
| sin scalar zero | +0.00% | +0.00% | 31.0 | 31.0 |
| sin scalar | -0.83% | -0.18% | 856.0 | 854.5 |
| sin one zero | -2.13% | +1.60% | 971.0 | 986.5 |
| sin rank zero | +0.59% | +0.16% | 2249.0 | 2252.5 |
| sin 64 | +0.46% | +0.52% | 75676.0 | 76071.0 |
| sin transposed 4x4x4 | +0.54% | +0.07% | 77911.0 | 77964.0 |
| sin_cos 64 | +0.78% | -0.62% | 153304.5 | 152351.0 |
| add scalar to 4096 | -0.28% | -0.92% | 54123.5 | 53624.5 |
| add row to 128x32 | -0.59% | -1.36% | 97147.5 | 95830.0 |
| add scalar integers | +0.00% | +0.00% | 15.0 | 15.0 |

Each build pair below is baseline / unified. Warm times are the means of
the two repeats for each version. A single first build is sensitive to host
load and compiler caching.

| Build | First (s) | Warm (s) | GNU size text (bytes) |
|---|---:|---:|---:|
| First trial | 31.89 / 34.04 | 11.07 / 10.97 | 1774154 / 1774442 |
| Without the cycle | 36.01 / 36.88 | 11.43 / 11.61 | 1774157 / 1774445 |

## Verification

- The first trial passed all 304 original tests in 26 suites. The 101 core
  tests built from source and the other 25 suites used the precompiled
  package. The 32 adapted tests and five focused tests passed separately.
  All three invalid scalar calls failed compilation for the expected reason.
- After removing the dependency cycle, all 45 targeted tests passed. This
  run covered the 32 adapted tests, the five focused tests and the eight
  original NumPy naming and dispatch tests. A separate consumer linked the
  precompiled package and checked scalar and batch sine, Riemann zeta and
  combinations with repetition. The complete 304-test suite ran on the
  first variant only.
- No macOS ARM64 measurements or documentation publication checks were
  performed. The overloads exist only in the experiment's staged package.
