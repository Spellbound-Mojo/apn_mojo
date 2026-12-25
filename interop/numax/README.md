# Convert an APN batch to a Numax tensor

Use `to_numax[dtype, rank]` to copy a dense APN batch to an independently
owned [Numax](https://github.com/ehsanmok/numax) tensor. The adapter is
optional. Only the project importing it needs Numax and MAX.

The [adapter tests](test_numax.mojo) use a separate environment with
Mojo 1.3.0 and [Numax 0.5.0](https://github.com/ehsanmok/numax/releases/tag/v0.5.0).
Run them on Linux x86-64 or Apple silicon from the repository root.

```sh
cd interop/numax
pixi run --locked example
pixi run --locked test
```

In an existing Numax project, make APN available to Mojo and add this
directory to its import path. For example, when using a source checkout,
pass both `-I /path/to/apn_mojo/src` and `-I /path/to/apn_mojo/interop/numax`.
See [pixi.toml](pixi.toml) for the channels and versions.

In a function that can raise, import `to_numax` from `apn_numax` and
pass the target type and rank. The [runnable example](example.mojo)
transposes a matrix before exporting it.

```mojo
var x = Batch[Integer]([1, 2, 3, 4, 5, 6]).reshape([2, 3])
var a = to_numax[DType.float64, 2](x.transpose())
print(a.dim[0](), a.dim[1]())  # 3 2
print(a.to_host())            # [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
```

Numax fixes the rank at compile time. `Dynamic[dtype, rank]` keeps each
dimension at runtime. A wrong rank raises before conversion. The tensor
owns a row-major copy, so updates on either side stay independent.
Omit `ctx` for a host tensor or pass a Numax device context with `ctx=`.
Conversion always starts on the host.

The adapter uses [APN's native conversion rules](../../docs/content/reference/batch.md#native-values).

- Integer destinations require whole values within range.
- Floating-point destinations round once, by default to nearest even.
  Use `rounding=RoundingMode.toward_positive` to change the rounding mode.
- A `Ball` contributes only its midpoint. Its radius is lost. Convert
  complex inputs by exporting the real and imaginary parts separately.
- To export a sparse batch, call `to_dense(max_elements=limit)` first.
  Choose a limit that fits your memory budget, including the native copy.

The tests compile with `--Werror` and check that Numax can add the exported
tensor to itself after the original batch changes.
