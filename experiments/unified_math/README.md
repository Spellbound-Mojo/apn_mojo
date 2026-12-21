# Unified math namespace

The [math catalog](../../scripts/math_api/catalog.py) defines 68 names. It
generates 244 scalar adapters at the root and 77 lifted overloads in each
namespace. The [maintainer guide](../../scripts/math_api/README.md) covers
regeneration.
Consumers import directly from `src` or a precompiled package. Both public
spellings use the same batch implementation. The shared Float
[sine and cosine kernel](CALL_PROFILE.md#library-implementation) is part
of the package.

The same expression works on Float scalars and broadcastable Float
batches of different ranks.

```mojo
from apn_mojo import sin, cos, exp

var result = sin(xs) * cos(ys) + exp(zs)
```

## Sparse inputs

A direct call to `sin(x)` accepts a scalar, dense batch or sparse batch.
The explicit `sparse_map[float.sin](x)` spelling also works.

```mojo
from apn_mojo import Batch, Float, SparseBatch, exp, sin

var a = Float(1)
var b = Batch[Float]([a])
var x = SparseBatch[Float](shape=[1_000_000, 1_000_000], fill=Float(0), indices=[7], values=[a])
var scalar = sin(a)
var dense = sin(b)
var sparse = sin(exp(x))
```

The implicit result of the last call is `sin(Float(1))`. The one exception
is `sin(exp(a))` at position 7. Both operations process one fill and one
exception each. The caller can inspect the result without materializing it.

### Scalar catalog and pair results

[`catalog.py`](../../scripts/math_api/catalog.py) records the scalar operation once. For example,
the following three records describe a single result for all four rounded
families, a real-only result and two real results in scalar return order.

```python
Unary("sin", REAL_COMPLEX)
Unary("erf", REAL)
Unary("sin_cos", REAL, ("sin", "cos"))
```

Each record has one numeric operand. The context is a keyword control.
`REAL` supplies the Float and Ball kernels. The Float adapter also accepts
Integer and Rational inputs with an explicit arithmetic context.
`REAL_COMPLEX` adds Complex and ComplexBall. Family records supply the
argument, context and result types. The family modules continue to own all
numerical algorithms.

[The scalar renderer](../../scripts/math_api/scalars.py) emits the family
adapters. [The batch renderer](../../scripts/math_api/declarations.py)
uses those operands, control arguments and promotion policies to generate
the batch signatures and root forwarding calls. Specialized Mojo helpers
handle cases such as clipping and magnitude. The catalog includes both
arities of `zeta` and separate context-taking forms for exact arithmetic.

```mojo
from apn_mojo import Float, SparseBatch, sin_cos

var x = SparseBatch[Float](
    shape=[1_000_000, 1_000_000], fill=Float.zero(),
    indices=[0, 17], values=[Float.zero(negative=True), Float(1)],
)
var s, c = sin_cos(x)
```

Here `s` has a positive-zero fill and entries at 0 and 17. The negative
zero at 0 is significant. The cosine fill is one and only 17 remains
stored in `c`. The same API works for `sici`, `shichi` and `fresnel`.

1. The existing family selectors choose the scalar callable. At compile
   time `_map1` and `_map1_pair` route dense inputs to `vmap` and sparse
   inputs to `sparse_map`. The executor, worker pool and error ordering
   are unchanged.
2. A successful sparse map evaluates the callable once per stored input
   and once at the first missing position, if any. There are three calls
   in this trillion-element example. An empty or fully stored input skips
   the fill. A failure can be replayed to recover the exact diagnostic.
3. For a pair, the shared indexed executor stores a tuple in each work
   slot. The same collector reads the slots for each field, using each
   field's own fill and representation equality. This takes two passes
   over the compact result and never evaluates the scalar callable again.
   It requires storage proportional to the number of stored entries and
   rank. It does not allocate a dense temporary or share the output indices.

The explicit forms `batch.sin_cos(x)` and `sparse_map[float.sin_cos](x)`
also work. A custom pure unary function returning `Tuple[R, R]` can use
`sparse_map` with or without a context. Mixed result families, nested
tuples remain outside this interface.

### Sparse operands

Named functions accept sparse inputs and scalars in any mapped position.
[Alignment](../../src/apn_mojo/batch/_alignment.mojo) combines sorted
exceptions and preserves the scalar argument order. Sparse inputs broadcast
on trailing axes. See the [tutorial](../../docs/content/tutorial/batches.md#combining-sparse-batches)
for expansion limits and [tests](../../tests/test_sparse_alignment.mojo)
for cases with overlapping exceptions, unused fills and empty axes.

```mojo
from apn_mojo import Integer, SparseBatch, add, divide, subtract

var xs = SparseBatch[Integer](
    shape=[1000000, 1000000], fill=Integer(2), indices=[7], values=[Integer(3)],
)
var shifted = add(xs, 1)          # fill 3, exception 4
var reflected = subtract(5, xs)  # fill 3, exception 2
var ratios = divide(5, xs)       # Rational fill 5/2, exception 5/3
```

[Operand binding](../../src/apn_mojo/batch/functions.mojo) supplies the current element and the
unchanged scalar arguments to the selected family kernel. The existing
sparse mapper evaluates the fill at the first gap and reports failures
in logical order. It does no work for empty inputs and skips an unused
fill on fully explicit inputs. Dense calls retain the broadcast planner
and the fast arithmetic operators. Controls such as the order of
`rootn`, the branch of `lambertw` and the repetition flag of `comb` are
never mapped. [Tests](../../tests/test_sparse_operands.mojo) exercise all 33 names,
including all four operand positions of `hyp2f1`.

### Sparse Boolean results

A [SparseMask](../../src/apn_mojo/batch/sparse_mask.mojo) stores the Boolean fill and the sorted
positions where that value flips. An explicit constructor takes `shape`,
`fill` and `indices`. `SparseMask.from_dense(mask, fill=True)` compresses
a dense mask. Inversion shares the index storage. The methods `count()`,
`any()` and `all()` use the shape and exception count.

```mojo
from apn_mojo import Float, SparseBatch

var xs = SparseBatch[Float](shape=[2, 3], fill=Float(0), indices=[4], values=[Float(1)])
var zeros = xs.is_zero()      # True fill, one exception at 4
var nonzero = ~zeros          # False fill, same position
var dense = nonzero.to_dense(max_elements=6)
```

Float and Complex batches expose `is_zero`, `is_finite`, `is_infinite`
and `is_nan`. Float also exposes `signbit`. Pure Boolean callbacks use
`sparse_map` with or without a scalar context. [Collection](../../src/apn_mojo/batch/sparse.mojo)
uses False as the encoding default when the input has no implicit
position, without evaluating any extra element. As with numeric results,
`fill_value()` returns None if there are no omitted positions.
See the [mask tests](../../tests/test_sparse_masks.mojo) for edge cases.

### Sparse reductions

`sum(x)` and `sum(x[~x.is_zero()])` both reduce a sparse Float input
without materializing it. The selected vector has its own logical order.
Use `sum(x, axis=1)` for a sparse vector of row totals. The
[shared lane driver](../../docs/content/architecture/reductions.md#sparse-lanes)
preserves rounding and error order for each reduction mode. The
[tests](../../tests/test_sparse_reductions.mojo) include trillion-element
shapes, Boolean selections, empty lanes and all five rounding modes.

### Checking the package

Use the locked environment on Linux. Run timings on an idle host.

```sh
pixi run --locked bash experiments/unified_math/check.sh
pixi run --locked bash experiments/unified_math/bench.sh
pixi run --locked bash experiments/unified_math/small.sh
pixi run --locked bash experiments/unified_math/profile_pairs.sh
```

By default the benchmark compares the explicit and unified spellings of
the same package. Set `BASELINE_SRC` to an older checkout's `src` directory
for the explicit side of `bench.sh` and the original variant of `small.sh`.
For the sparse pair cases, the original variant computes sine and cosine
separately. Both candidate variants use one call to the pair kernel.

### Public package comparison

We compared `19cc05e` with `f092658` on an Intel Core i9-9980HK running Linux
x86-64 and stable Mojo 1.3.0 (421b1046). Both builds used `-O3` and
`--fp-mode=contract=off`. The main benchmark ran on one logical CPU with one
APN worker, four warm-up pairs and 60 measured pairs in alternating order.
Both binaries returned the expected checksum on every run.

| Workload | Baseline median | Unified median | Median paired time change |
|---|---:|---:|---:|
| Scalar sine | 712 ns | 716.5 ns | +0.85% |
| Rank-zero sine | 2,176 ns | 2,163 ns | −0.30% |
| Sine on 64 elements | 65,609.5 ns | 66,096.5 ns | +0.86% |
| Sine and cosine on 64 elements | 132,200.5 ns | 72,004.5 ns | −45.47% |
| Add a scalar to 4,096 integers | 58,807 ns | 58,626.5 ns | −0.15% |
| Sparse sine with two exceptions | 2,194 ns | 2,206 ns | +0.64% |

The other nine workloads also stayed within 1% by median paired time.
The candidate executable grew from 2,172,432 to 2,175,648 bytes.
Three isolated warm builds per version took a median of 8.155 seconds
for the baseline and 7.951 seconds for the candidate. The initial builds
overlapped with the tests and are excluded from this comparison.

The separate small-input benchmark used all six orders of the three
variants, with 60 measured triples on each of two physical cores. The
explicit and unified calls in the candidate produced byte-identical
`.text` sections. Their median paired times differed by at most 0.53%.
The shared Float pair kernel accounts for the main speedup. For 64 sparse
exceptions, the single pair call took 41.44% less time than the two
separate baseline maps.

### Historical verification at `74c10a5`

On High-RAM Linux x86-64 Colab with Mojo 1.3.0 (421b1046), 37 dense
and root dispatch tests and 28 sparse tests passed. The sparse suites
passed against the precompiled package and again under AddressSanitizer.
All seven catalog tests and 12 expected compile failures passed. These
are focused checks of the experiment. The measurements and staging commands below refer to the
experimental revisions. Use commit `74c10a5` for the final staging tools.

### Storage limits

- The [sparse call diagnostics](#unsupported-sparse-calls) reject mixed dense
  and sparse inputs until the caller explicitly chooses a storage type.
- Reductions, Boolean indexing and `batch.where` remain outside the catalog.
  Sparse views and further storage formats are later work.

### Results for the scalar catalog and pairs

These results are from the original 35-name unary catalog at `33f4f3b`.

Stable Mojo 1.3.0 (421b1046) on High-RAM Linux x86-64 Colab passed
all 312 repository tests. The 101 core tests used source and the other
211 used the precompiled package. The 47 optimized experiment tests,
23 AddressSanitizer checks and four Python catalog tests passed. All
ten sparse tests passed again with a precompiled consumer. Twelve
invalid calls produced the expected diagnostics in each import mode.
macOS ARM64 remains unverified.

The extended `small.sh` workload measures the first six cases again
alongside five calls to `sin_cos`. Dense pairs use the existing
`batch.sin_cos` as the baseline. The baseline for sparse pairs is two
separate calls to `sparse_map`, one for sine and one for cosine. The
staged explicit version uses `sparse_map[float.sin_cos]`. The unified
version uses `sin_cos(x)`. All sparse shapes have a trillion positions,
a zero fill and the indicated number of nonzero entries.

The harness ran all six program orderings ten times per core after a
warm-up sweep. It used one APN worker and binary64 inputs. To cover the
second pair of cores after running `small.sh` on CPUs 0 and 1, run
`taskset -c 2,3 pixi run --locked python3 experiments/unified_math/small.py build/small`.
The table combines 240 matched triples on one VM. Times are medians in
nanoseconds. The percentage columns show medians of paired time ratios.
The last column shows the four per-core medians against the original.
Positive numbers mean longer calls.

| Workload | Original ns | Explicit ns | Unified ns | Unified vs explicit | Unified vs original | Core medians |
|---|---:|---:|---:|---:|---:|---:|
| Scalar | 884.0 | 904.5 | 901.5 | -0.83% | +1.85% | +1.20 to +2.50% |
| Dense one zero | 964.0 | 937.5 | 939.0 | -0.13% | -2.28% | -3.12 to -1.76% |
| Rank zero | 2254.0 | 2262.5 | 2307.0 | +2.24% | +2.30% | +1.38 to +2.86% |
| Dense one nonzero | 1835.0 | 1850.0 | 1895.0 | +2.42% | +2.82% | +1.27 to +3.09% |
| Sparse two | 2439.0 | 2458.5 | 2458.0 | -0.24% | +0.51% | -0.39 to +1.80% |
| Sparse chain | 6710.5 | 6691.0 | 6674.5 | -0.41% | -0.56% | -2.04 to -0.15% |
| Pair dense one zero | 1167.0 | 1169.0 | 1169.0 | +0.53% | +0.69% | -0.17 to +1.27% |
| Pair dense 64 | 111921.0 | 114273.0 | 114431.0 | +0.01% | +1.66% | +1.27 to +2.34% |
| Pair sparse constant | 391.0 | 332.0 | 332.5 | +0.31% | -14.49% | -14.79 to -14.19% |
| Pair sparse two | 5008.5 | 4890.5 | 4906.5 | +0.03% | -2.20% | -2.49 to -1.06% |
| Pair sparse 64 | 116863.0 | 120152.0 | 120045.5 | +0.37% | +2.54% | +1.28 to +2.89% |

The two staged programs had byte-identical executable `.text` sections.
The sparse pair saved 14.49% on a constant input and 2.20% with two
entries. With 64 entries it took 2.54% longer, with an increase on every
core. The dense pair of length 64 took 1.66% longer. The original Float
implementation evaluated the same point kernel twice. One sparse map shares
scheduling and input access, but it also stores pairs before collecting
each component. The [follow-up profile](PAIR_PROFILE.md) measures those costs
separately and compares the current collector with two single-pass
variants. Keep the shared two-pass collector in the experiment.
The [scalar profile](CALL_PROFILE.md) compares call order, scalar
composition and a single sine/cosine kernel evaluation per precision
step. That last variant now runs in the scalar library on this branch.

### Results for the earlier 31-operation sparse trial

All runs used stable Mojo 1.3.0 (421b1046) on High-RAM Linux x86-64 Colab.
All 312 repository tests passed. The 101 core tests used the staged source
and the remaining 211 used the precompiled package. All 42 experiment tests
passed, including 32 adapted tests, five original dispatch tests and five
sparse tests. The five sparse tests also passed as a precompiled consumer.
AddressSanitizer passed 18 tests. All seven intentionally invalid calls
failed compilation with the expected diagnostics.

The comparison uses the existing scalar, `batch` and `sparse_map` calls as
the baseline. The unified program calls the package root. The sparse cases
have a million rows and a million columns, except the fully stored case
which has 64 logical elements. Each run used one APN worker. The benchmark
started on logical CPU 0. After the compiler and tests exited, the same
binaries were timed on CPUs 1, 2 and 3 in sequence.

```sh
for cpu in 1 2 3; do
    taskset -c "$cpu" python3 experiments/unified_math/compare.py build/A build/B
done
```

The table pools 60 alternating pairs per core on one VM. The two time
columns give medians over 240 samples each. Change compares those medians.
Paired median gives the median of the 240 individual percentage changes.
The last column gives the range of the four per-core paired medians.
Positive values mean longer calls.

| Workload | Existing ns | Unified ns | Change | Paired median | Core medians |
|---|---:|---:|---:|---:|---:|
| sin scalar zero | 31.0 | 31.0 | +0.00% | +0.00% | +0.00 to +0.00% |
| sin scalar | 841.0 | 855.5 | +1.72% | +1.92% | +0.96 to +2.89% |
| sin one zero | 977.0 | 1023.5 | +4.76% | +5.09% | +2.75 to +6.30% |
| sin rank zero | 2266.0 | 2332.0 | +2.91% | +2.38% | +1.30 to +3.67% |
| sin 64 | 75356.0 | 76117.5 | +1.01% | +0.56% | +0.34 to +1.14% |
| sin transposed 4x4x4 | 77044.5 | 77486.5 | +0.57% | +0.79% | +0.59 to +1.45% |
| sin_cos 64 | 151992.0 | 153187.5 | +0.79% | +0.40% | +0.22 to +0.62% |
| add scalar to 4096 | 54030.0 | 54088.5 | +0.11% | -0.10% | -0.47 to +0.23% |
| add row to 128x32 | 103522.0 | 101647.5 | -1.81% | -2.60% | -3.70 to +0.01% |
| add scalar integers | 15.0 | 15.0 | +0.00% | +0.00% | +0.00 to +0.00% |
| sin sparse constant | 196.0 | 195.0 | -0.51% | -0.53% | -2.01 to +0.76% |
| sin sparse 2 | 2436.0 | 2468.5 | +1.33% | +0.93% | +0.31 to +2.10% |
| sin sparse 64 | 78052.5 | 78724.5 | +0.86% | +0.85% | +0.28 to +1.36% |
| sin fully stored 64 | 77047.0 | 78008.5 | +1.25% | +0.83% | +0.09 to +1.07% |
| sin(exp) sparse 2 | 6615.5 | 6795.5 | +2.72% | +2.41% | +1.38 to +2.85% |

First builds took 40.10 s for the baseline and 38.36 s for the unified
package. The two warm builds per variant averaged 12.38 s and 12.75 s.
The text segment grew by 320 bytes, from 1,810,916 to 1,811,236. The
executables occupied 2,163,872 and 2,167,968 bytes respectively.

The prototype preserves the storage model and matches the scalar results.
On this host, the largest paired median increase was 5.09% for a dense
vector containing one zero. The chained sparse case took 2.41% longer.
Both increased on all four cores. These measurements include code layout
and the surrounding benchmark. They do not isolate dispatch cost.
Those results motivated the follow-up below. macOS ARM64 remains untested.

### Unsupported sparse calls

The generated declaration checks for mixed storage before selecting a
kernel. For example, `batch.add(x, dense)` with a sparse `x` reports
`add cannot mix SparseBatch and Batch operands.` The diagnostic suggests
bounded explicit conversion. Scalar controls do
not select an overload. Unsupported families and contexts keep their own
diagnostics. The 55 dedicated rejection overloads per namespace from the
earlier trial have been removed.

To reproduce the precompile check on Linux,
run the following in the locked environment.

```sh
mkdir -p build/pkg
pixi run --locked prlimit --as=12000000000:12000000000 --core=0:0 -- \
    mojo precompile src/apn_mojo -o build/pkg/apn_mojo.mojoc
```

### Small-input follow-up

Repeated on a second High-RAM Linux x86-64 Colab VM with stable Mojo
1.3.0 (421b1046). In 60 alternating pairs with the original mixed
benchmark, the one-zero vector went from +5.09% on the first VM to
−4.83% on the second. The rank-zero and sparse chain deltas were +1.40%
and +0.73% on the second VM. This run used the previous prototype.

The original six workloads in the small benchmark isolate each loop
and fix its input, result access and iteration count. The current script
also includes five pair workloads. Run on an otherwise idle Linux VM with GNU binutils.

```sh
pixi run --locked bash experiments/unified_math/small.sh
```

It builds three programs at `-O3` from the same file path. **Original**
uses the library from `src`. **Explicit** uses the staged package with
`batch.sin` and `sparse_map`. **Unified** uses the same staged package
with root `sin` and `exp`. All three use the same scalar spelling, one
APN worker and binary64 inputs. Each of two cores runs all six orderings
once for warm-up and ten times for measurement. This gives 120 matched
triples. The script prints the raw samples and compares executable
`.text` sections. Percentages are medians of the within-triple ratios.
Positive numbers mean longer calls.

The table uses the 31-operation binaries on an idle VM. The last column shows
an earlier isolated run before simplifying the diagnostic context types.
The `.text` digest for each variant was unchanged across the two builds.

| Workload | Original ns | Explicit ns | Unified ns | Unified vs explicit | Unified vs original | Earlier vs original |
|---|---:|---:|---:|---:|---:|---:|
| Scalar | 882.0 | 882.0 | 883.5 | +0.06% | +0.11% | +0.29% |
| Vector with one zero | 851.0 | 847.0 | 852.0 | −0.30% | −0.41% | −0.92% |
| Rank zero | 2178.0 | 2165.0 | 2188.0 | +1.64% | +0.70% | +0.18% |
| Vector with one nonzero | 1769.0 | 1774.5 | 1768.5 | +0.09% | −0.34% | −0.54% |
| Sparse with two entries | 2419.5 | 2417.5 | 2419.0 | +0.27% | +0.27% | +0.93% |
| Sparse chain with two entries | 6609.5 | 6602.5 | 6578.0 | −0.75% | −0.66% | +0.70% |

Each workload uses sine except the chain, which computes `sin(exp(x))`.
The time columns show medians across runs. A ratio of those medians can
differ from the median paired change, even in sign. All six paired
medians versus the original are within 1% in both isolated runs. This
does not establish a speedup or a bound on other workloads.

In the earlier sparse trial, both staged spellings emitted an extra
`Batch` move in the dense loop. The loop grew from 6,601 to 6,617 bytes,
with seven static move calls instead of six and 80 extra bytes of stack
space. This does not establish a tensor data copy. Forcing the helper
and family selectors to inline left the executable instructions unchanged.
Allowing the global `Batch` move constructor to inline grew that loop
to 6,924 bytes and affected unrelated code.

Moving the storage choice into `_map1` removes the intermediate return
through `_apply_unary`. The dense loop returns to 6,601 bytes, six
move calls and the original stack frame. This keeps the global move
policy and execution infrastructure intact. The two staged spellings
produce byte-identical executable `.text` in this benchmark. Even with
identical instructions, rank-zero timings differed by 1.64% between those
spellings. The evidence supports keeping the simpler mapper. It does
not support attributing the earlier 5.09% change to namespace dispatch.

The 31-operation generator passed all 312 repository tests across 27 suites
on Linux x86-64 Colab. The 101 core tests imported source and the
remaining 211 imported the precompiled package. All 42 experiment
tests and 18 AddressSanitizer checks passed. The five sparse tests
also passed against the package. All 12 invalid calls failed with the
expected messages through both source and package imports. These
checks cover representative invalid calls across the generated surface.
macOS ARM64 remains unverified.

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
   This is the original dense-only layout. With `--sparse`, the corresponding
   trait accepts both storage types. Multiple mapped operands use the
   disjunction of their `_Lifted` predicates. A context, branch number or
   repetition flag cannot activate the batch overload.

The staging script checks coverage against the reviewed export inventory and
checks every staged Mojo file against the baseline. It adds 77 forwarding
overloads for 68 names, with no loop, array allocation, numerical operation,
broadcast plan or scheduling code in those overloads. `batch.where` is a
mask operation with no matching root scalar operation. It stays in `batch`,
as do constructors, joins and axis reductions. Family declarations remain
available for explicit mapping, including `vmap[float.sin]`.

## Reproduce the original layouts on Linux Colab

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

For these two layouts the benchmark changes only the package include path
and the `ops` import.
It builds in A B B A A B order and measures the last two executables on one
pinned logical CPU, with one APN worker, four discarded warm-up pairs and 60
measured pairs in alternating order. Each executable reports integer
nanoseconds per call and a checksum. The checksum guards the workload. The
functional tests check numerical results independently.

## Limits of the experiment

The catalog covers the existing scalar and lifted operations with
matching names. Existing docstrings and the reviewed export inventory
remain inputs to the migration checks. Adding a new public name also
requires documentation, export review and tests. Direct mapping of
user functions remains available via `vmap` and `sparse_map`.

Preserve the dependency direction of the second trial when moving the
generated declarations into the distributed package. Review keyword
conventions and recheck the public API documentation and examples.
Benchmark results apply to the pinned CPU and sampled inputs only.

## Original results on Colab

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

## Original verification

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
