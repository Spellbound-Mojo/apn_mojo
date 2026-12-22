# Text and JSON

## Deliberate text parsing

`Integer("123")` parses strict decimal text by default: an optional sign and
leading zeros are fine, while surrounding whitespace, underscores, base
prefixes, and trailing junk are rejected. Both the constructor and
`Integer.parse` accept the same opt-in flags:

- `base=0` auto-detects `0b`, `0o`, and `0x` prefixes (defaulting to decimal).
- `allow_prefix=True` accepts the matching prefix when you specify an explicit base.
- `allow_whitespace=True` trims surrounding ASCII whitespace.
- `allow_underscores=True` allows digit separators like `"1_000_000"`.

## Keep every digit in storage

Printing and `to_string()` format each family cleanly: decimal integers,
reduced fractions, and shortest round-tripping decimals for `Float` and
`Complex` (plus `notation="positional"`, `"scientific"`, `"hexadecimal"`, and
`digits=n` options on `Float`).

When saving values to disk or sending them to another language, use
`to_json()` / `from_json()`:

- Large numbers are stored as canonical decimal strings so JSON readers in any
  language preserve every digit.
- `Integer`, `Rational`, `Float`, and `Complex` support both scalar and batch
  JSON, keeping exact format metadata (precision and exponent bounds).
- `ExactComplex`, `Ball`, and `ComplexBall` support scalar JSON (ball batches
  currently support text output only).

<!-- example: docs/examples/conversion.mojo -->

If you want native hardware numbers instead of lossless serialization, use
`to_native[dtype]()`—see [Native values](../reference/batch.md#native-values).

## Bounding conversions

When parsing or formatting untrusted input, pass `limits=ConversionLimits(...)`
to cap resource use. You can reuse one `ConversionLimits` object across calls—
each call gets a fresh budget, and later arithmetic isn't constrained by it.
`None` means unlimited; `0` allows none of that resource.

| Setting | What it caps |
|---|---|
| `max_input_bytes` | Raw input bytes before trimming or unescaping |
| `max_output_bytes` | Bytes in the formatted output |
| `max_digits` | Numeric payload digits parsed or written |
| `max_values` | Logical numeric values (including batch elements) |
| `max_allocated_bytes` | Cumulative allocation requests during the conversion |

Cap request or file size *before* buffering large payloads into memory, and
reject oversized records instead of truncating them. See the
[common reference](../reference/conversion.md) for exact grammars, JSON schemas,
and typed `ConversionError` handling.
