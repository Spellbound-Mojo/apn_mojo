# Troubleshooting

Before debugging further, make sure you are running from the directory
containing `pixi.toml` with the pinned compiler and `-I src`:

```sh
pixi run --locked mojo --version
pixi run --locked mojo run -I src your_program.mojo
```

Then compare your failing call with a working program in the
[Example gallery](../examples/index.md) or the [Quick reference](quick-reference.md).

## Common problems

| Symptom | Fix |
|---|---|
| `module 'apn_mojo' not found` | Install `apn_mojo` from [Mojo Forge](../start/installation.md#install-with-pixi-mojo-forge) (`pixi add apn_mojo`), or pass `-I src` when running from a checkout. |
| Native integer overflows before reaching `Integer` | Wrap native variables in `Integer(...)` *before* doing the arithmetic—converting an already-overflowed native int can't restore lost bits. |
| `if batch_a > batch_b:` fails to compile | Batch comparisons return a `Mask`; call `.any()` or `.all()` to get a `Bool`. |
| `native < value` fails to compile | Put the APN value on the left (`value > native`) or wrap the native number (`Integer(native) < value`). |
| Length-1 vector fails inside `vmap` | `vmap` requires equal lengths along mapped axes. Pass a scalar (`in_axes=None`) to share a value, or use `+` / `batch.*` / `lift` for broadcasting. See [shape rules](../reference/batch.md#higher-rank-arithmetic). |
| Mutating a slice doesn't change the original batch | Slices are independent snapshots. Assign directly through the original batch (`values[1:3] = 0`). |
| Small slice keeps a huge allocation alive | Views share their backing buffer. Detach with `Batch[T](slice.to_list())` when you want to free the rest. |
| JSON parsing fails | Check the [JSON schema](../reference/conversion.md#json): large numbers must be canonical strings, with exact field names and types. |
| `ConversionLimits` didn't cap later arithmetic | Limits apply per conversion call—pass `limits=` to each parse/format call; they don't cap arithmetic or total process RAM. |
| `vmap(add)` or `vmap[apn_mojo.add]` rejected | Use compile-time brackets with a single-family function, e.g. `vmap[apn_mojo.float.add]()`. |
| Mapped lambda can't capture a local variable | Pass runtime values as explicit arguments (with `in_axes=None` to share them). |
| Exact `lift` fold fails on `1/3` or `sqrt(2)` | Exact `Float`/`Complex` folds require intermediates that fit in finite binary fractions. Pass `lift[f](exact=False)` if per-step rounding is what you want. |
| `Ball` batch operators or JSON fail to compile | `Ball`/`ComplexBall` batches don't define operators or batch JSON; use `batch.add`, `batch.exp`, `vmap`, or `lift`. |
| Function returns an indeterminate `Ball` | Part of the input interval fell outside the function's domain (e.g., dividing by an interval containing `0`). |
| Function raises `max_precision` exceeded | Check the function and argument in the message, then raise `context.max_precision` if the extra work makes sense (this doesn't change output precision). See [Precision and accuracy](precision.md). |
| `Ball` bounds stay wide at higher precision | Check input uncertainty, correlated repeated variables (`x - x`), or proximity to a singularity. Recompute from the original exact inputs rather than widening an already-wide ball. |
| `to_float_if_certain` returns `None` | The interval spans multiple rounded floats under that context. Recompute at higher working precision, tighten input bounds, or ask for fewer output bits. |
| More threads didn't speed up a batch | Short runs and some mapping signatures stay serial. Check [Parallel mapping](../reference/batch.md#parallel-mapping) and [Threads](../reference/batch.md#threads). |
| `to_list()` still returns APN types | Use `to_native[dtype]()` for native numbers (and keep `shape()` separately). Note that `Ball` export keeps midpoints only. |
| Native integer export rejects a fraction | Call `batch.floor`, `batch.ceil`, `batch.trunc`, or `batch.round` first; integer export requires exact whole numbers. |

## Reading error messages

Error messages name the failing operation and suggest a remedy. Batch errors
include the zero-based logical index, and parser errors include UTF-8 byte
offsets. Messages are written for humans and may change—don't parse them as
stable error codes. Use the typed recovery APIs below when your code needs to
branch on specific errors.

## Recovering from conversion failures

Use `ConversionLimits.convert[T](callback) raises ConversionError -> T` to tell
a [conversion limit](../reference/conversion.md#what-limits-count) breach apart
from bad syntax or numerical traps. Catch the error directly around the call
(propagating through a plain `raises` function widens it to `Error` and drops
the typed fields).

See the [typed recovery example](../tutorial/errors.md#inspect-a-typed-error):

- **`failure.limit` (non-empty `ConversionLimitError`):** Tells you the limit
  `name`, the `allowed` cap, and the minimum `requested` amount at the point of
  failure. Check your resource policy before retrying with a higher cap.
- **`failure.limit` (`None`):** Malformed input, invalid options, or a
  numerical trap—read `failure.cause` for details (raising limits won't help).
- **`failure.element` & `failure.offset`:** Zero-based batch element index and
  UTF-8 byte offset where available.

Pass the callback's `limits` parameter to a single conversion and let its error
propagate; reuse your original `ConversionLimits` object for future calls.

## Checking shapes before a batch operation

Import `shape_size`, `broadcast_shape`, and `ShapeErrorKind` from `apn_mojo` to
validate dimensions before calling batch operations:

- `shape_size(shape, expected=len(values)) raises ShapeError -> Int` validates a
  proposed reshape (omit `expected` to check only the product).
- `broadcast_shape(left, right) raises ShapeError -> List[Int]` validates
  trailing-axis broadcasting and returns the resulting shape.

Inspect `failure.kind` (`negative_dimension`, `overflow`, `size_mismatch`, or
`incompatible`), plus `failure.axis`, `failure.actual`, and `failure.expected`
(all axes are zero-based).
