# Installation and first run

## Supported platforms

APN Mojo 1.0.3 targets **Mojo 1.3.0** on **Linux x86-64** and **Apple Silicon
macOS**. Check the
[Mojo system requirements](https://docs.modular.com/mojo/requirements/) for OS
prerequisites.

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
pixi run --locked docs-test              # Compile and check every documentation example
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
