# Installation and first run

## Supported platforms

APN Mojo 1.0.3 targets **Mojo 1.3.0** on Linux x86-64 and Apple Silicon macOS.
For Mojo 1.3.0, [work from a source checkout](#work-from-a-checkout) using the
locked Pixi environment. If you are on Mojo 1.2.x,
[install the 1.0.2 package](#install-the-package) instead.

Check the [Mojo system requirements](https://docs.modular.com/mojo/requirements/)
for OS prerequisites.

## Work from a checkout

Install [Pixi](https://pixi.sh/), clone the repository, and verify your setup:

```sh
git clone https://github.com/Spellbound-Mojo/apn_mojo.git
cd apn_mojo
pixi install --locked
pixi run --locked mojo --version
pixi run --locked mojo run -I src --Werror docs/examples/first_integer.mojo
```

Run commands from the checkout root (where `pixi.toml` lives). `--locked` pins
the compiler and dependencies to `pixi.lock`, and `-I src` tells Mojo where to
find `apn_mojo`. That last command runs this program:

<!-- example: docs/examples/first_integer.mojo -->

## Upgrading from 1.0.2

Rebuild your code with Mojo 1.3.0 in a fresh checkout environment so you don't
pick up a package compiled for Mojo 1.2.

APN Mojo 1.0.3 renames a few public symbols and keyword arguments for
consistency across scalars and batches:

| In 1.0.2 | In 1.0.3 |
|---|---|
| `union(a, b)` or `ball.union(a, b)` | `hull(a, b)` or `ball.hull(a, b)` |
| `complex_ball.union(a, b)` | `complex_ball.hull(a, b)` |
| `batch.sin(values=x)` | `batch.sin(value=x)` |
| `batch.add(a=x, b=y)` | `batch.add(left=x, right=y)` |

What else is new in 1.0.3:

- **Unified scalar and batch math:** Import `sin`, `add`, and other math
  functions straight from `apn_mojo` and pass scalars, dense `Batch`, or
  `SparseBatch` inputs with the same argument names. Length-1 vectors broadcast
  automatically (masks still require matching shapes).
- **Sparse batches:** Store a fill value and its exceptions with
  [`SparseBatch`](../tutorial/batches.md#sparse-batches-with-a-fill-value)
  (`exp` on a zero-filled sparse batch yields a one-filled sparse batch).
- **Typed errors:** Inspect conversion-limit and shape errors cleanly; see
  [Errors and recovery](../tutorial/errors.md#inspect-a-typed-error).

## Run your own program

Import the types you need from `apn_mojo`. Because arithmetic and conversions
can raise on invalid inputs (like dividing by zero), mark `main` with `raises`:

```sh
pixi run --locked mojo run -I src --Werror path/to/your_program.mojo
```

Mojo compiles `apn_mojo` directly with your program—no separate build step or
Python runtime is needed. From another directory, pass the absolute path to
this checkout's `src` directory with `-I`.

## Tests and examples

Try the interactive tour or run the test and documentation suites:

```sh
pixi run --locked example                # Run the Integer tour
pixi run --locked test --timeout 1500    # Functional tests (compiled one suite at a time)
pixi run --locked test --suite ball      # Run just one suite
pixi run --locked docs-test              # Compile and check all 71 doc examples
```

Run Mojo compilations one at a time to stay within memory limits (the runner
caps compiler memory at 12 GB on Linux and warns on macOS where that cap isn't
available). For AddressSanitizer or reference benchmarks, see the
[development guide](../contributing/development.md) and
[benchmark guide](../contributing/benchmarks.md).

To build or preview the docs locally:

```sh
pixi run --locked -e docs docs-check
pixi run --locked -e docs docs-serve
```

Next: keep the [Quick reference](../guides/quick-reference.md) handy, or jump
into the [Tutorials](../tutorial/index.md).

## Install the package

For **Mojo 1.2.x**, `apn_mojo` 1.0.2 is available on the
[Modular community channel](https://github.com/modular/modular-community)
(requires `mojo-compiler >=1.2.0,<1.3.0a0`). For Mojo 1.3.0, use a
[source checkout](#work-from-a-checkout).

Create a new Pixi project with the package:

```sh
pixi init apn-start \
  --channel https://conda.modular.com/max \
  --channel https://repo.prefix.dev/modular-community \
  --channel conda-forge
cd apn-start
pixi add "apn_mojo==1.0.2" "mojo==1.2.0"
```

Save the [starter program](#work-from-a-checkout) as `first_integer.mojo` next
to `pixi.toml` and run it without `-I src`:

```sh
pixi run mojo run first_integer.mojo
```

In an existing Pixi project, add those three channels to `pixi.toml`:

```toml
[workspace]
channels = ["https://conda.modular.com/max", "https://repo.prefix.dev/modular-community", "conda-forge"]
```
