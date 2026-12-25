# Development

Start with the [design principles](../architecture/principles.md) before
changing arithmetic or storage. They define the exactness and ownership
guarantees your changes must preserve. The sections below cover setup,
focused checks, and the Mojo practices used in the implementation.

## Environment

Set up your development environment using Pixi as described in the
[installation guide](../start/installation.md). Run the commands below from
the project directory containing `pixi.toml`.

- The default Pixi environment pins **Mojo 1.3.0** (`421b1046`) from Modular's stable channel. Keep `pixi.toml` and `pixi.lock` together when updating the compiler.
- The `comparison` environment adds Python reference libraries (`mpmath`, `gmpy2` with MPFR and MPC, and `python-flint` with Arb) and requires Cargo to build Rug.
- The `docs` environment provides MkDocs and Pygments.

The `test` and `docs-test` runners use `systemd` or `prlimit` on Linux to
enforce a 12 GB compiler memory cap. On macOS they warn and run without
the cap. The benchmark report uses Linux CPU affinity controls.

## Mojo 1.3 notes

APN Mojo 1.0.3 targets the [Mojo 1.3.0 release](https://mojolang.org/releases/v1.3.0/).
Resolve the lockfile for both Linux x86-64 and macOS ARM64 and verify
each platform separately.

- Standard library numeric limits and atomic orderings use lowercase names.
- `Layout` takes `length=`, immutable origins use `ImmAnyOrigin`, and string
  views use `StringSpan`. Nullable pointers use `Optional[Pointer[...]]`.
- Batch cleanup uses `is_trivially_deinitable` from `std.traits`. Batch
  storage and tuple results use the `TypeList.Map` generator.
- Mask tiles store a byte per lane. In Mojo 1.3.0, consecutive
  `SIMD[.bool, 8]` values in a list were only one byte apart despite
  reporting a size of eight bytes.
- When borrowing a significand, `vmap` copies the two words using
  `align_of[Integer]()`. A significand inside a Float can start at an
  address that lacks the alignment of a two-word SIMD vector.
- Mojo reserves `union`. Use `hull(a, b)` or `ball.hull(a, b)` for real
  intervals and `complex_ball.hull(a, b)` for rectangles. The hull includes
  any gap between the inputs.
- The `guard` keyword replaces its experimental spelling, so internal precision
  overrides use `guard_bits` as their argument name.
- Tuple type mappers accept `AnyType`, then constrain supported numeric leaves
  to `ImplicitlyCopyable & Deinitable`, because standard library tuples can
  now contain non-movable elements.
- Conversion quotas query the empty string's public `capacity_bytes()`.
  Heap string accounting follows the pinned standard library's eight-byte
  rounding and `Atomic[Int]` reference-count header.
- Ownership tests explicitly destroy source owners before checking retained
  views and returned values. The compile-only tests in
  `experiments/unified_math/check.sh` also check that Mojo rejects stale
  borrows after a list append, a scalar replacement or an Integer result
  buffer move. These checks cover both the quotient and the remainder
  borrowed from normalized division scratch. They also check that the
  two-buffer right shift and single-limb multiplication reject overlapping
  input and output. Use the single-buffer shift overload or
  `_multiply_by_limb` for in-place operations. The sine and cosine views
  must borrow the buffers that hold their limbs, including when a caller
  unwraps the optional result.

Ball's addition and subtraction wrapper, `_sum`, uses `@always_inline`.
ComplexBall addition calls it for both components. On Linux x86-64 with
Mojo 1.3.0 at `-O3`, the hint reduced median time for ComplexBall addition
by 4–9% at 53, 256 and 1024 bits. Results for real balls varied by precision
and run. The benchmark executable's `.text` section grew by 2,896 bytes
(about 1%). These measurements used the report's addition and subtraction
cases in a dedicated driver, with and without the hint, on one CPU.
Each of two runs used 20 samples per case and build, reversing the order
in the second run. Recheck this tradeoff when updating the compiler.

Use the verification commands below when updating the compiler pin. Include
functional suites, documentation programs, API extraction and package
precompilation. Ownership changes also need focused AddressSanitizer checks.
Run numerical reference comparisons and representative benchmarks to check
compiler changes to arithmetic and code generation.

For 1.0.3, Linux x86-64 and macOS ARM64 produced byte-identical results
for all 555 numerical cases. Each platform also passed 673 comparisons
against saved independent references. All 530 tests in 43 suites passed
on both platforms at `-O3` and at `-O1 --sanitize=address`, with `--Werror`
and floating-point contraction disabled. Both hosts produced identical
`apn_mojo.mojoc` files. We ran every suite and all 77 documentation
programs in clean Pixi environments with only the precompiled library
installed. Each program produced the expected output.

On macOS with Apple Clang 21, Mojo 1.3.0 requests the LLVM AddressSanitizer
symbol `__asan_version_mismatch_check_v8`. If linking fails on that symbol,
use LLVM's matching sanitizer runtime for the instrumented builds. The
1.0.3 checks used conda-forge's `compiler-rt23_osx-arm64` 23.1.7 in a
separate environment. The instrumented builds linked
`libclang_rt.asan_osx_dynamic.dylib` explicitly and added its directory to
the runtime search path.

## Repository layout

| Path | Purpose and Contents |
|---|---|
| `src/apn_mojo/` | Core library source code, organized by numeric family plus `batch/` and `common/` (see the [Module map](../architecture/overview.md#module-map)). |
| `tests/test_apn.mojo` | Functional test suite: cross-feature test scenarios using `std.testing` assertions. |
| `tests/test_batch_refinements.mojo` | Shared batch contracts: borrowed storage, retained views, failure cleanup, broadcasting policies and budgeted interchange. |
| `tests/test_batch_construction.mojo`, `tests/test_batch_json.mojo`, `tests/test_batch_promotions.mojo`, `tests/test_mask_layout.mojo` | Focused construction, interchange, operator-type and Mask layout contracts. |
| `tests/test_lift_inputs.mojo` | Mixed numeric inputs, Ball contexts and enclosures, fold seeding, scalar broadcasting, and failure cleanup. |
| `tests/test_vmap_results.mojo` | Tuple and Optional result borrowing, partial-result cleanup, and nested Ball outputs. |
| `tests/test_execution.mojo` | Shared elementwise execution: chunk readers, failure ordering, cleanup and frontend coordinates. |
| `tests/test_ball.mojo` | Ball suite: inclusion of exact results, tightness, kinds, comparisons, sets, text and hashes. |
| `tests/test_float_utilities.mojo` | Float utilities suite, with shortest decimals checked against `tests/fixtures/shortest_decimal.txt` (written from Python's `repr` by `tests/fixtures/shortest_decimal.py`), and decimal conversions at large exponents against `tests/fixtures/large_exponent_decimal.txt` (written from Arb's balls by `tests/fixtures/large_exponent_decimal.py`). |
| `tests/test_interning.mojo` | Interning suite: representation identity and order, `FloatKey` and `ComplexKey`, and `stable_hash` vectors. |
| `tests/test_number_theory.mojo` | Number-theory suite, checked against `tests/fixtures/number_theory.txt` (written by gmpy2 through `tests/fixtures/number_theory.py`). |
| `tests/run.py` | Bounded build and test runner managing memory caps and timeouts; it builds each `tests/test_*.mojo` as its own executable, and `--suite NAME` runs one. |
| `tests/benchmarks/` | The consolidated report: its case catalog, the workers for apn_mojo, Rug and python-flint, and the differential check. |
| `scripts/` | Tooling for documentation audits, reference generation, and validation; `generate_function_tables.py` (comparison environment) writes `src/apn_mojo/ball/_tables.mojo`, certified by mpmath's interval arithmetic. |
| `docs/content/` | Markdown source files for this documentation site (configured in `mkdocs.yml`). |
| `docs/examples/`, `docs/examples.json` | Maintained code examples and their verified standard outputs. |
| `docs/theme/`, `docs/hooks.py` | Custom MkDocs site theme and build hooks. |

Temporary build artifacts and micro-benchmarks belong in `build/` or `.cache/`,
both of which are git-ignored.

## Maintaining elementwise math

Keep the numerical algorithm in its family module. Add its scalar contract
to `scripts/math_api/catalog.py` and run `python3 scripts/math_api/generate.py`.
The generator updates the root and batch declarations and their exports.
Complete the generated docstrings in the Mojo files. The maintainer guide in
`scripts/math_api/README.md` covers kernel imports, tests and export review.

Use `pixi run --locked bash experiments/unified_math/check.sh` on Linux to
exercise the catalog, expected diagnostics, sparse inputs and dense suites
through the root namespace. The [batch architecture](../architecture/batches.md#from-a-scalar-function-to-a-batch)
describes how these entry points share execution.

## Verification gates

Run the suites affected by the changed components. Use focused AddressSanitizer
checks when ownership changes; reserve full sweeps for an explicit request.
The commands below include both focused and full-suite forms:

| Command | What it checks |
|---|---|
| `pixi run --locked test --timeout 1500` | All `tests/test_*.mojo` suites, compiled separately at `-O3` |
| `pixi run --locked test --suite ball --timeout 1500` | One suite; replace `ball` with another suite name |
| `pixi run --locked python3 tests/run.py --asan --timeout 3400` | The suites under AddressSanitizer at `-O1` |
| `pixi run --locked report --check-only --area <area>` | Results against GMP, MPFR and MPC (Rug) and FLINT and Arb (python-flint), once per case |
| `pixi run --locked -e docs docs-check` | Documentation inventory, strict site build, links, anchors and search |
| `pixi run --locked python3 scripts/api_docs.py --check` | `docs/api.json` against docstrings generated by `mojo doc` |
| `python3 scripts/math_api/generate.py --check` | Checked-in math declarations, exports and unfinished docstrings |
| `pixi run --locked docs-test` | Every maintained example, compiled with `--Werror` and checked for expected output |

Build times depend on the suite, compiler cache and machine. A cached test
executable starts quickly; a cold build can take several minutes.

The harness caches binaries by source hash and compiler identity. If neither
changes, the next run executes the cached binary immediately. AddressSanitizer
builds use `-O1`, retaining the workaround for a runner crash observed with
Mojo 1.1.0 at `-O0 --sanitize=address`.

Before a commit, measure only the speedup of the functions the change is
about, on the scalar benchmark or by cycle counts, and run nothing else: the
suites, AddressSanitizer, `compare`, the differential check and the corpus
are not gates before a commit. Changes affecting the public API still update
documentation, docstrings and verified examples.

### Iterating on a kernel

Choose the suites that exercise the area you changed. Each is a separate
executable, typically taking about a minute to compile and seconds to run.
For elementary functions, use:

1. Correctness: `pixi run --locked test --suite elementary` (every rounding
   mode against MPFR's fixtures, ball inclusion and Arb's tightness), and
   `--suite constants` after touching `ball/_tables.mojo`.
2. Speed: `pixi run --locked report --area float_function --area ball_function`
   times our functions against MPFR and Arb; add `--baseline HEAD` for a
   before-and-after column. For where the time goes, run the worker's `calls`
   command under callgrind (see [Benchmarks](benchmarks.md#attributing-time)).

Before a commit, measure the changed functions' speedup and nothing else (see
above).

When submitting changes:

- Arithmetic modifications require passing the affected functional suites.
- Changes to pointer manipulation or memory ownership require focused
  AddressSanitizer checks of the affected ownership paths
  (`--asan --suite NAME`).
- Numerical changes require running `compare` against reference libraries.
- Changes affecting the public API require updating documentation, docstrings, and verified examples.

## Mojo practices

### Scalar compiler workarounds

These checks used Mojo 1.3.0 (`421b1046`) on Linux x86-64 at `-O3`.

- **Remove `_taken`**. Use `var q, r, _ = parts^` to consume a division
  result. Like the swap helper, this emitted no retains or releases for
  the two heap integers. Unpacking `parts` without `^` added one atomic
  increment and one release per integer.
- **Retain the argument slots**. Constructing a present argument and
  reading its precision through a non-inlined call took 2.19 ns with
  `_FormatSlot` and 3.45 ns with `Optional[FloatFormat]` (both 40 bytes).
  `_ComplexContextArgument` took 3.47 ns (136 bytes) versus 5.02 ns
  (144 bytes) for `Optional[ComplexContext]` plus the uniform flag.
  Measurements are medians of eight alternating million-call samples on
  one pinned CPU.
- **Use `guard case` in `_destination_context`**. Binding the optional
  context emitted the same 27 instructions as checking it and calling
  `.value()`.
- **Retain `Integer._words_copy`**. Its loop compiled to 70 instructions
  versus 77 with `fill_with` and 84 with `List(source)`. For fallible
  sequential construction, `List` and `Array` accepted `fill_with` with
  an inferred lambda parameter and released all heap integers on failure
  at each index of a five-element buffer. Parallel chunks still need
  separate cleanup.

### Other compiler notes

The following performance observations date to Mojo 1.1. Remeasure affected
paths before changing a workaround on a newer compiler.

- **Lambdas**: Use the syntax `lambda (x: T, y: T) raises -> R: expr`. Lambdas that capture closures cannot be passed as compile-time parameters to `vmap` or `lift`. Because lambda bodies must be single expressions, in-place updates are written as `acc.__iadd__(x)`.
- **Struct return costs**: Returning large structs (such as multi-limb results or `Optional` types) across non-inlined function boundaries incurs a 15–20 ns overhead. Inline small fast paths, and prefer sentinel values over `Optional` wrappers in internal kernels.
- **Reference counting**. Copying heap-allocated structs triggers atomic reference count increments and decrements. Pass arguments by borrowing (`ref`), and prefer `rebind_var` over `rebind` for owned variables. Both `x and y` and `x if c else y` can copy a heap result. Use statements in hot paths.
- **Large optional payloads**. Adding call sites for `Optional.take()` moved it out of line and slowed 53-bit Ball `sin` by 12%. Check instruction counts when adding calls in hot paths.
- **Fast paths beside slow ones**: The compiler hoists cheap computations out of the branches of an inlined function, so an inlined fast path can pay for its alternatives' setup. Keep the alternatives behind one `@no_inline` call, and choose an operation at compile time (`_float_operation_of[operation]`) rather than at run time in one function. A large function with many live values spills: a small hot routine can run faster out of line, with its operands in registers. Measure both.
- **Constant tables**: A `comptime` `Array` or `SIMD` table indexed at run time is copied to the stack on every call (an `Array` needs `materialize`). A string literal is static data: encode entries as printable characters and read them through `unsafe_ptr()` (see `_RECIPROCAL_SEEDS`).
- **Native wide integers**: Use native `UInt128` and `UInt256` types along with `count_leading_zeros` and `count_trailing_zeros`. Variable 256-bit divisions lower to bit-serial routines; for inner loops, prefer reciprocal multiplication.
- **Compiler warnings**: Compiling with `--Werror` flags unused variables; declare variables only in the code paths where they are initialized.
- **Trait declarations**: Traits added via `__extension` are invisible to modules compiled before the extension is imported. All library types must declare trait conformances directly on their definitions.
- **Constraints on types**: A `where` clause cannot evaluate a call to a library function, even a compile-time one, so overload resolution cannot search a type list. Give the types a marker trait and test `conforms_to(T, Marker)`; a `comptime assert` in a body may call functions.
- **Unreachable code**: `abort()` returns `Never`, and code after `comptime assert False` counts as unreachable; under `--Werror` both are errors. Assert the condition itself (`comptime assert T == A or T == B`) and write no code after `abort()`.
- **Owned generic values**: A `var` argument whose type is only known to be `IterableOwned` cannot be abandoned or rebound; consume it with `iter(value^)`, whose iterator is movable.
- **Converting from `None`**: The literal `None` has type `type_of(None)`, not `NoneType`; an implicit constructor that accepts the literal takes `type_of(None)`. One taking `NoneType` is not found for it.
- **Float64 elementary functions**: `std.math`'s `exp2`, `log2` and `**` on `Float64` are good to about $2^{-31}$ relatively (measured over 200,000 arguments), `cbrt` to about $2^{-42}$, and `exp2` is not exact at integers. Build powers of two from their bits (`bitcast`), refine an estimate with a Newton step in `Float64` or on an exact residual, and never let a result's correctness rest on these functions' accuracy.
- **Scratch storage**. Keep spans tied to their owners. Long division takes a single mutable span and addresses its regions by range. Integer roots use separate owners when a kernel needs independently writable arguments. Casting a stack pointer to `MutUntrackedOrigin` can hide writes from the compiler. A native quotient once read back the initial zeros after writing its limbs through such a pointer.

## Performance discipline

Before optimizing, estimate how much time the change could save. Measure it
against the same workload and an unchanged baseline, then record the method
and results in the relevant architecture chapter. The
[benchmark guide](benchmarks.md) describes the measurement protocol.
Keep the change only when its measured gain justifies the added complexity.
