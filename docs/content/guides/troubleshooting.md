# Troubleshooting

First check that you are running from the directory containing `pixi.toml`,
with the pinned compiler and the local source path:

```sh
pixi run --locked mojo --version
pixi run --locked mojo run -I src your_program.mojo
```

Then compare the failing call with a related [example](../examples/index.md)
and its [API declaration](../reference/index.md).

| Symptom | What to check |
|---|---|
| `module 'apn_mojo' not found` | Pass `-I src` from the project directory, or an absolute path to that directory's `src`. |
| A native integer calculation overflows before conversion | Convert the native operands to `Integer` before the arithmetic. Converting an already overflowing native result cannot restore it. Arbitrary-width integer literals have their own exact constructor. |
| A batch comparison cannot be used as a condition | It returns a `Mask`; call `.any()` or `.all()`. |
| `native < value` fails to compile | Put the library value on the left, or convert the native value to the appropriate library type. |
| A one-element vector does not broadcast | Operators on two vectors require equal lengths, as do mapped extents in `vmap`. Share a scalar, or use an elementwise `batch.*` function or a lifted broadcasting call. See the [shape comparison](../reference/batch.md#higher-rank-arithmetic). |
| Updating a slice variable leaves the original unchanged | Assign through the original batch, such as `values[1:3] = 0`. |
| JSON input is rejected | Check the exact [schema](../reference/conversion.md#json). Numeric payload fields are canonical strings; field types and required metadata matter. |
| A conversion limit does not affect later work | Pass `limits=` to each conversion. It does not impose a general arithmetic or process-memory limit. |
| A small slice keeps a large allocation alive | The slice retains its backing storage. Copy its elements into a new batch when you need to release that storage. |
| `vmap(add)` or `vmap[apn_mojo.add]` is rejected | Use brackets and a single family declaration, such as `vmap[apn_mojo.float.add]()`. |
| A mapped function cannot capture a local variable | Pass it as an argument, using `in_axes=None` when it should be shared. Context objects hold only their documented numerical settings. |
| An exact lifted fold cannot represent an intermediate | Use `lift[f](exact=False)` if per-step rounding is appropriate. Exact folds raise for intermediates such as one third that are not finite binary fractions. |
| Ball batch operators or JSON fail to compile | Use `batch.add`, `batch.exp`, or other supported functions, or map scalar ball functions through `vmap`. Those batch operators and JSON are not implemented. |
| An operation returns an indeterminate ball | Check whether part of the input interval is outside the function's domain, such as a divisor containing zero. |
| A function exceeds `max_precision` | Check the function and argument in the error. Increase the context's working budget if that work is justified; this does not change the requested output precision. See [precision and accuracy](precision.md). |
| Interval bounds stay wide at higher precision | Check input uncertainty, repeated use of correlated inputs, proximity to a singularity, and the function's working budget. Recompute from original inputs; changing a result's format cannot restore lost information. |
| `to_float_if_certain` returns `None` | The enclosure does not establish one rounded result under that context. Recompute more accurately, improve uncertain inputs, or choose a less demanding target precision. |
| A larger thread count does not speed up a batch | The work may be too short or use a serial mapping signature. Inspect [parallel mapping](../reference/batch.md#parallel-mapping) and [thread controls](../reference/batch.md#threads). |
| `to_list()` still returns APN numbers | Use `to_native[dtype]()` for native values and keep `shape()` separately. A Ball midpoint export discards its uncertainty. |
| Native integer export rejects a fraction | Choose `batch.floor`, `batch.ceil`, `batch.trunc`, or `batch.round` first if that rounding is intended; integer export itself is exact. |

## Understanding error messages

Read the operation name and remedy in the error message. An element failure
also includes its logical index; a configuration error can occur before any
element is visited. The messages are written for people and may change, so
do not parse them as stable error codes.

For an unexplained failure, prepare a small reproduction as described in
[Try and review the API](review.md).

## Recovering from conversion failures

Use `ConversionLimits.convert[T](operation) raises ConversionError -> T` when
the next step depends on whether a [conversion limit](../reference/conversion.md#what-limits-count)
was exceeded. Catch the error directly around this call. On Mojo 1.3, a
function declared with plain `raises` propagates an `Error` and loses the
typed fields. Direct calls to parsers and formatters keep that behavior.

The [typed recovery example](../tutorial/errors.md#inspect-a-typed-error)
shows how to inspect `failure.limit` when parsing an Integer.

- A `ConversionLimitError` gives the setting `name`, the amount `allowed`
  and the minimum amount `requested` at the failing check. Further input
  could require more. Check your resource policy before retrying.
- An empty `failure.limit` covers malformed input and other failures such as
  invalid options or numerical traps. Use `failure.cause` for the original
  diagnostic. Increasing a conversion limit cannot fix these failures.
- `failure.element` gives the zero-based logical batch position when the
  budget check or JSON reader knows it. Reader errors also supply the
  zero-based byte `offset`. Family-specific errors raised outside the reader
  can carry additional coordinates only in the original diagnostic.

Pass the supplied `b` to exactly one conversion and let its error propagate.
This works with text constructors, `parse`, `to_string`, `from_json` and
`to_json` wherever they accept `limits=`. Each call to `convert` creates
a fresh diagnostic record outside the conversion budget. Reuse the original
`limits` for later calls. Keep the callback's copy local to this operation.

## Checking shapes before a batch operation

Import `shape_size`, `broadcast_shape` and `ShapeErrorKind` from `apn_mojo`.
These checks use the same dimension rules as the batch layout. Existing
batch methods still raise plain `Error`.

- `shape_size(shape, expected=len(values)) raises ShapeError -> Int` checks
  a proposed reshape. Omit `expected` to check only the dimension product.
- `broadcast_shape(left, right) raises ShapeError -> List[Int]` checks both
  inputs and their common trailing-axis broadcast shape. Operations that
  require equal vector lengths or equal mask shapes have stricter rules.

Catch either call with `except failure` and inspect `failure.kind`.
For `negative_dimension` and `overflow`, `axis` identifies the offending
dimension and `expected` gives its lower or upper bound. For `incompatible`,
`axis` belongs to the broadcast result and `actual` and `expected` are the
left and right dimensions. For `size_mismatch`, compare the two element
counts. There is no axis in that case. All axes are zero-based.
