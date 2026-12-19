# Installation and first run

## Supported platforms

For **Mojo 1.3.0**, [work from a checkout](#work-from-a-checkout) of the
`nightly` branch. Its lockfile pins the stable compiler and dependencies.
[Pixi](https://pixi.sh/) installs the compiler and dependencies for
Linux x86-64 and macOS on Apple silicon. Check the
[Mojo system requirements](https://docs.modular.com/mojo/requirements/)
for operating-system and toolchain prerequisites.

## Work from a checkout

Install Pixi, clone the repository, and enter the project directory:

```sh
git clone --branch nightly https://github.com/Spellbound-Mojo/apn_mojo.git
cd apn_mojo
pixi install --locked
pixi run --locked mojo --version
pixi run --locked mojo run -I src --Werror docs/examples/first_integer.mojo
```

Run the documentation's commands from the checkout root, which contains
`pixi.toml`. `--locked` keeps dependency versions
fixed to `pixi.lock`, and `-I src` tells Mojo where to find the library. The
last command runs the following program.

<!-- example: docs/examples/first_integer.mojo -->

## Run your own program

Import the types you need, such as `Integer` or `Float`, from `apn_mojo`.
Arithmetic and conversions can raise errors, so declare a `def main() raises`
entry point when you want those errors to propagate:

```sh
pixi run --locked mojo run -I src --Werror path/to/your_program.mojo
```

Mojo compiles the library along with your program, so you can run it without
a separate library build or Python runtime. If you invoke Mojo from another
directory, pass an absolute path to this checkout's `src` directory.

## Tests and examples

Run the Integer tour on either platform:

```sh
pixi run --locked example                # Integer tour
```

Run the functional tests and check the examples on either platform:

```sh
pixi run --locked test --timeout 1500    # Functional suites, compiled one at a time
pixi run --locked docs-test              # Compile examples and check their output
```

Run only one Mojo compilation at a time. Both runners cap compiler memory
at 12 GB on Linux and warn about the missing cap on macOS. The functional
runner caches each suite's binary. Use `--suite ball`, for
example, to run just the ball suite. AddressSanitizer and numerical comparisons
need additional time or dependencies; see the
[development guide](../contributing/development.md) and
[benchmark guide](../contributing/benchmarks.md).

To build or serve the documentation on either platform, use the separate
Pixi `docs` environment:

```sh
pixi run --locked -e docs docs-check
pixi run --locked -e docs docs-serve
```

Continue with the [Integer tutorial](../tutorial/integers.md), or compare the
[number families](../index.md#number-families).

## Install the package

For **Mojo 1.2.x**, the [Modular community channel](https://github.com/modular/modular-community)
provides `apn_mojo` 1.0.2. This precompiled package requires
`mojo-compiler >=1.2.0,<1.3.0a0`. For Mojo 1.3.0, use the
[source checkout](#work-from-a-checkout).

To install the package in a new Pixi project, run the following commands.

```sh
pixi init apn-start \
  --channel https://conda.modular.com/max \
  --channel https://repo.prefix.dev/modular-community \
  --channel conda-forge
cd apn-start
pixi add "apn_mojo==1.0.2" "mojo==1.2.0"
```

Save the [example above](#work-from-a-checkout) as `first_integer.mojo`
beside the new project's `pixi.toml`. Pixi installs the package where Mojo
can find it, so you can omit `-I src`.

```sh
pixi run mojo run first_integer.mojo
```

In an existing Pixi project, add the three channels to `pixi.toml` and run the
same `pixi add`:

```toml
# pixi.toml
[workspace]
channels = ["https://conda.modular.com/max", "https://repo.prefix.dev/modular-community", "conda-forge"]
```
