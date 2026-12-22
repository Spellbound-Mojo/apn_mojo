# Errors and recovery

## Read the remedy

Checked failures raise a Mojo `Error` naming what failed and how to fix it.
Batch failures include the zero-based logical index (even on strided or reversed
views), and text/JSON parse errors include the UTF-8 byte offset.

Not every unusual math input raises:

- `Float` and `Complex` return `inf` or `NaN` unless you enable traps on your
  `ArithmeticContext` (see [Special values](../reference/float.md#special-values)).
- `Ball` and `ComplexBall` return an indeterminate ball when an input interval
  leaves the domain (see [Ball reference](../reference/ball.md)).

Catch errors where your program can choose a fallback—for instance, replacing a
zero divisor and retrying:

<!-- example: docs/examples/recovery.mojo -->

## Inspect a typed error

When your code needs to branch on *why* a conversion or shape check failed—not
just log an error string—use the typed entry points:

- **`ConversionLimits.convert`** raises `ConversionError` so you can check
  `failure.limit` (limit hit vs. bad syntax), `failure.offset`, and
  `failure.element`.
- **`shape_size`** and **`broadcast_shape`** raise `ShapeError` with a
  `ShapeErrorKind` enum (`negative_dimension`, `overflow`, `size_mismatch`,
  `incompatible`).

Catch the typed error right around that call: letting it propagate out of a
plain `raises` function converts it to a generic `Error`. See
[Recovering from conversion failures](../guides/troubleshooting.md#recovering-from-conversion-failures)
for every field.

<!-- example: docs/examples/typed_recovery.mojo -->

## Transactional updates

Updates only commit after the entire calculation succeeds. If division by zero
happens on the last element of a batch, the destination batch—and any copies or
slices—keeps all its original values. The same holds for slice/mask updates and
failed parses.

Fix the bad input or settings and retry. Error message wording is meant for
humans and may improve over time, so branch on typed errors rather than parsing
message strings.

## Common failures and fixes

| Problem | What to do |
|---|---|
| Division by zero in exact math | Guard against zero in your caller or pass a nonzero divisor. |
| Negative shift count | Pass a nonnegative shift, or shift the other way. |
| Negative exponent on `Integer ** n` | Call `pow_rational` for an exact reciprocal power. |
| Negative input to `isqrt` | Pass a nonnegative integer. |
| Batch shape mismatch | Check trailing dimensions (match or `1`) for operators/`batch.*`, or equal mapped extents for `vmap`. |
| Using a `Mask` in `if` | Call `.any()` or `.all()` to reduce it to a `Bool`. |
| Invalid text or JSON | Fix the input syntax or enable `allow_whitespace` / `allow_underscores` / `allow_prefix`. |
| Native conversion overflow | Pick a wider native type or keep the APN value. |
| `ConversionLimits` exceeded | Trim the input or raise the relevant limit if your policy allows it. |
| `max_precision` exceeded | Inspect the function and argument in the error, then raise `context.max_precision` if warranted. |
| `to_float_if_certain` returned `None` | Recompute from original inputs with higher precision or tighten input bounds. |

## System memory limits

Checked size guards catch many oversized requests, but running out of physical
RAM can still terminate the process. `ConversionLimits` only caps a single
parse/format call—not later arithmetic or wall-clock time. See
[Support and limitations](../guides/status.md).

Next: [Text and JSON](conversion.md).
