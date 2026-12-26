# Installation and first run

## Supported platforms

APN Mojo 1.0.3 targets **Mojo 1.3.0** on **Linux (x86-64 and ARM64)** and
**Apple Silicon macOS**. Check the
[Mojo system requirements](https://docs.modular.com/mojo/requirements/) for OS
prerequisites.

## Install with Pixi (Mojo Forge)

Install [Pixi](https://pixi.sh/), then add `apn_mojo` from
[Mojo Forge](https://forge.mojolang.org)
(`https://prefix.dev/channels/mojo-forge`):

```sh
pixi init my-project \
  -c https://conda.modular.com/max \
  -c https://forge.mojolang.org \
  -c conda-forge
cd my-project
pixi add mojo apn_mojo
```

If you already have a `pixi.toml`, add `"https://forge.mojolang.org"` to your
workspace channels and run `pixi add apn_mojo`:

```toml
[workspace]
channels = [
    "https://conda.modular.com/max",
    "https://forge.mojolang.org",
    "conda-forge",
]
platforms = ["linux-64", "linux-aarch64", "osx-arm64"]

[dependencies]
mojo = "==1.3.0"
apn_mojo = ">=1.0.3"
```

Run your program directly with Pixi—no `-I` include flag or separate build step
is needed:

```sh
pixi run mojo run --Werror my_program.mojo
```

Because arithmetic and conversions can raise on invalid inputs (such as
dividing by zero), mark `main` with `raises`.

## Work from a checkout

To run the bundled examples, browse the source, or contribute, clone the
repository and install the locked environment:

```sh
git clone https://github.com/Spellbound-Mojo/apn_mojo.git
cd apn_mojo
pixi install --locked
pixi run --locked mojo --version
pixi run --locked mojo run -I src --Werror docs/examples/first_integer.mojo
```

Run checkout commands from the directory containing `pixi.toml`. `--locked`
pins the compiler and dependencies to `pixi.lock`, and `-I src` points Mojo at
the local `src` tree. That last command runs this program:

<!-- example: docs/examples/first_integer.mojo -->

## Tests and examples

From a checkout, run the tour, functional tests, and documentation suites:

```sh
pixi run --locked example                # Run the Integer tour
pixi run --locked test --timeout 1500    # Functional tests (compiled one suite at a time)
pixi run --locked test --suite ball      # Run just one suite
pixi run --locked docs-test              # Compile and check every standalone example
pixi run --locked docs-docstring-test    # Compile and check every docstring example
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
