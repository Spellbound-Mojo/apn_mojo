# apn_mojo.rational

Exact fractions kept in lowest terms with positive denominators. See the
[Rational tutorial](../tutorial/rationals.md) for hands-on examples and
[Rational batches](batch.md#rational-batches) for arrays of fractions.

```text
from apn_mojo import Rational, pow_rational, root_exact
from apn_mojo import rational  # single-family functions for vmap / lift
```

## Quick lookup

| What you want to do | Use |
|---|---|
| **Create & convert fractions** | [`Rational`](#Rational) (`numerator`, `denominator`, `parse`, `to_string`, `to_json`, `to_integer_exact`, `to_native_exact`) |
| **Signed integer powers & exact roots** | [`pow_rational`](#pow_rational), [`root_exact`](#root_exact) |
| **Exact rounding to `Integer`** | [`floor`](#floor), [`ceil`](#ceil), [`trunc`](#trunc), [`round`](#round) |
| **Rational GCD & LCM** | [`gcd`](#gcd), [`lcm`](#lcm) (import from `apn_mojo.rational`; root `gcd`/`lcm` are for `Integer`) |
| **Named arithmetic for `vmap`/`lift`** | [`add`](#add), [`subtract`](#subtract), [`multiply`](#multiply), [`divide`](#divide), [`reciprocal`](#reciprocal), [`abs`](#abs), [`minimum`](#minimum), [`maximum`](#maximum), [`clip`](#clip) |

## Operators & family mixing

- `+`, `-`, `*`, `/` stay exact when combining `Rational`, `Integer`, native
  integers, or integer literals in any order.
- Mixing with `Float` or a typed native float produces a `Float`, rounded once
  from the exact fraction and the float's stored value.
- Comparisons between library types compare exact mathematical values. Put the
  `Rational` on the left when comparing with a typed native number.
- `Int(x)` requires a whole number that fits in native `Int`. Use
  `to_integer_exact()` for an arbitrary-precision `Integer`, or `floor`, `ceil`,
  `trunc`, and `round` to round to an `Integer`.

## Exact text

Parse decimals and fractions directly from strings so nothing rounds through a
hardware float first: `"0.1"` becomes `1/10`, and `"1.25e-3"` becomes `1/800`.

```text
integer  := [+-]? digits
fraction := integer "/" integer
decimal  := [+-]? (digits ("." digits?)? | "." digits)
            ([eE] [+-]? digits)?
```

Digits must be ASCII. Leading zeros and signed zeros normalize cleanly. Fraction
components cannot contain decimal points or exponents, and denominators cannot
be zero. Prefixes like `0x`, infinities, NaNs, and trailing text are rejected.
Zero with a huge exponent parses without expanding; a huge nonzero expansion
raises a checked size error.

## JSON and limits

JSON records must already be canonical: positive denominator, coprime numerator
and denominator, and `"0"`/`"1"` for zero (no `+` sign, leading zeros, or `-0`).
Use the text constructor when unreduced inputs like `"2/4"` need normalization.

Under [`ConversionLimits`](conversion.md#what-limits-count), one rational counts
as one logical value. Input digits count written significand and exponent
digits (not zeros implied by an exponent). Text output drops `/1` for whole
numbers; JSON always includes both numerator and denominator.

<!-- api: rational -->
