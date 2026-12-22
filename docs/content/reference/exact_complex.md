# apn_mojo.exact_complex

Exact Gaussian rationals ($a + bi$ where $a, b \in \mathbb{Q}$). Use
`ExactComplex` when complex fractions need to stay completely exact, then call
`to_complex(context=...)` when you are ready to round or call elementary
functions.

See the
[exact complex tutorial](../tutorial/complex.md#keep-complex-fractions-exact)
for a runnable walkthrough. `ExactComplex` is scalar-only (not a `Batch` element
type).

```text
from apn_mojo import ExactComplex
from apn_mojo import exact_complex
```

## Quick lookup

| What you want to do | Use |
|---|---|
| **Create & convert Gaussian rationals** | [`ExactComplex`](#ExactComplex) (`real`, `imag`, `to_complex`, `to_string`, `to_json`) |
| **Exact arithmetic & signed integer powers** | `+`, `-`, `*`, `/`, [`add`](#add), [`subtract`](#subtract), [`multiply`](#multiply), [`divide`](#divide), [`reciprocal`](#reciprocal), [`pow_int`](#pow_int) |
| **Exact rational square root** | [`sqrt_exact`](#sqrt_exact) |
| **Conjugate, squared norm & hash** | [`conjugate`](#conjugate), [`norm_sqr`](#norm_sqr), [`stable_hash`](#stable_hash) |

## Arithmetic, powers & square roots

- `+`, `-`, `*`, and `/` stay exact with `ExactComplex`, `Rational`, `Integer`,
  or integer literals on either side; division by zero raises. Construct
  explicitly with `ExactComplex(1, 2)` (there is no implicit conversion).
- `pow_int(z, n)` accepts any integer exponent (`pow_int(0, 0)` is `1`; negative
  exponents take the reciprocal).
- `sqrt_exact(z)` returns the principal square root (`Re >= 0`, and `Im >= 0`
  when `Re == 0`) if and only if both parts are rational, and `None` otherwise:
  `sqrt_exact(3 + 4i)` is `2 + i`, while `sqrt_exact(i)` is `None`.

## Text, JSON and hashing

The text form (for example, `"ExactComplex(1/2, 3)"`) round-trips through the
constructor. JSON uses a version-1 record containing two canonical `Rational`
records (`real` and `imag`). `ExactComplex` is `Hashable` for `Dict` keys, and
`stable_hash` returns its APNH-64 hash (tag 5).

<!-- api: exact_complex -->
