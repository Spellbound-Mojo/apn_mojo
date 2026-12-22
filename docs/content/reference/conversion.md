# apn_mojo.common

Shared conversion safety limits (`ConversionLimits`), typed conversion and shape
errors (`ConversionError`, `ConversionLimitError`, `ShapeError`), and
representation-based dictionary keys (`FloatKey`, `ComplexKey`, `BallKey`).

Start with [Text and JSON](../tutorial/conversion.md) and
[Inspect a typed error](../tutorial/errors.md#inspect-a-typed-error) for
hands-on examples.

```text
from apn_mojo import (
    ConversionLimits, ConversionError, ConversionLimitError,
    ShapeError, ShapeErrorKind,
    FloatKey, ComplexKey, BallKey,
)
```

## Quick lookup

| What you want to do | Use |
|---|---|
| **Cap input bytes, digits, values, or memory** | [`ConversionLimits`](#ConversionLimits) |
| **Catch & inspect conversion limit failures** | [`ConversionError`](#ConversionError), [`ConversionLimitError`](#ConversionLimitError) |
| **Validate reshapes or broadcast shapes** | [`ShapeError`](#ShapeError), [`ShapeErrorKind`](#ShapeErrorKind), [`shape_size`](batch.md#shape_size), [`broadcast_shape`](batch.md#broadcast_shape) |
| **Use floats, complex numbers, or balls as `Dict` keys** | [`FloatKey`](#FloatKey), [`ComplexKey`](#ComplexKey), [`BallKey`](#BallKey) |

## What limits count

Pass `limits=ConversionLimits(...)` to any parser, formatter, or JSON call to
bound its resource use. Each call gets a fresh budget, and later arithmetic is
unaffected. Unset fields (`None`) are unlimited; `0` allows none of that
resource.

| Limit | What it counts |
|---|---|
| `max_input_bytes` / `max_output_bytes` | Raw input bytes (before trimming/unescaping) or returned output bytes |
| `max_digits` | Numeric payload digits parsed or written (including written exponents; signs and prefixes don't count) |
| `max_values` | Logical numeric values (including batch elements) |
| `max_allocated_bytes` | Cumulative allocation requests during the conversion (freeing temporaries does not restore budget) |

Float format metadata (precision, exponent bounds) and batch shapes don't count
toward `max_digits`, though byte and allocation limits still cover them. Always
bound transport/file sizes before buffering untrusted input.

## Integer text

`Integer.parse` and `Integer(text, ...)` accept ASCII digits (and case-insensitive
letters for bases above 10), an optional leading sign before any prefix, and
leading zeros. `base=0` auto-detects `0b`, `0o`, and `0x` prefixes (defaulting
to decimal). With an explicit base and `allow_prefix=False`, prefix-like
characters are read as ordinary digits when valid in that base (e.g.,
`Integer.parse("0b10", 16)` is `2832`). Enable `allow_whitespace=True` or
`allow_underscores=True` when you want to allow them.

Other family grammars: [Rational](rational.md#exact-text),
[Float](float.md#text-and-json), [Complex](complex.md#text-and-json),
[ExactComplex](exact_complex.md#text-json-and-hashing),
[Ball](ball.md#text-keys-and-scope), and
[ComplexBall](complex_ball.md#text-hashing-and-batches).

## JSON

Versioned JSON records store large numbers as canonical decimal strings so any
language can read them without losing digits:

```json
{"version":1,"family":"integer","value":"18446744073709551616"}
```

Rank-1 batches use version 1; other ranks use version 2 with an explicit `shape`:

```json
{"version":1,"family":"integer-batch","values":["18446744073709551616","-7"]}
```

```json
{"version":2,"family":"integer-batch","shape":["2","3"],"values":["1","2","3","4","5","6"]}
```

- `Integer`, `Rational`, `Float`, and `Complex` support both scalar and batch
  JSON (saving Float/Complex default formats too).
- `ExactComplex`, `Ball`, and `ComplexBall` support scalar JSON only.
- Decoders accept field reordering and standard JSON whitespace, reject
  duplicate/unknown fields, comments, and trailing commas, and report UTF-8 byte
  offsets and logical element indices on failure. See
  [wire formats](../architecture/conversion.md#wire-formats).

## Representation keys

`Float`, `Complex`, and `Ball` are not directly `Hashable` under numeric
equality because values like `-0.0` and `+0.0`, or different precisions of `1.0`,
compare numerically equal. Wrap them in `FloatKey`, `ComplexKey`, or `BallKey`
to hash and compare by exact stored representation (format, zero sign, NaN
class, midpoint/radius). See
[representation identity](../architecture/float.md#representation-identity-and-hashing).

<!-- api: common -->
