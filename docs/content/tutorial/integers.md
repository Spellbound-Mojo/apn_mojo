# Integer values

## Begin with an Integer

Use [`Integer`](../reference/integer.md) whenever whole numbers might grow past
64-bit limits. `Integer()` gives you zero, or you can pass a native integer (up
to 64 bits), an integer literal of any width, or a string. `Integer(2) ** 100`
stays completely exact.

Wrap native integer variables *before* an operation that could overflow—once a
native `Int` overflows, converting it to `Integer` can't bring the lost bits
back. Plain integer literals keep their full width automatically.

Copies have value semantics: `var saved = value` stays unchanged even after you
update `value`. Big integers share immutable storage under the hood until you
modify them, so copies are cheap.

## Arithmetic and division

`+`, `-`, `*`, `**`, `//`, and `%` stay exact within memory limits. Integer
exponents must be nonnegative, and `0 ** 0` is `1`.

True division (`/`) always returns an exact
[`Rational`](../reference/rational.md): `Integer(7) / 3` gives `7/3`, while
`Integer(7) // 3` gives `2`. For negative exponents that produce exact
fractions, use [`pow_rational`](../reference/rational.md#pow_rational).

When dividing negative numbers, pick the sign convention your math expects:

| Call | Quotient rule | Remainder rule |
|---|---|---|
| `div_rem_floor(a, b)` or `a // b`, `a % b` | Round toward $-\infty$ | Zero or same sign as `b` |
| `div_rem_trunc(a, b)` | Round toward `0` | Zero or same sign as `a` |
| `div_rem_euclid(a, b)` | Make remainder nonnegative | `0 <= r < abs(b)` |

All three satisfy `a == q * b + r` and raise on division by zero. Call the
matching `div_rem_*` function whenever you need both quotient and remainder
(standard `divmod` isn't supported).

<!-- example: docs/examples/integer_values.mojo -->

## Signed bits and comparisons

Bit operations (`&`, `|`, `^`, `~`) work as infinite-width two's complement.
Right shifts round toward $-\infty$ (so `Integer(-7) >> 1` is `-4`), and shift
counts must be nonnegative. `magnitude_bit_length()` counts the bits in
`|value|` (`0` for zero).

Comparisons return `Bool`, and `Bool(value)` is `False` only for zero. When
comparing with a typed native integer, put the `Integer` on the left
(`value > native`) or wrap the native value (`Integer(native) < value`), since
Mojo's built-in integer comparisons don't know about `Integer`.

## Return to native code

`Int(value)` and `value.to_native_exact[DType.uint8]()` check that the value
fits in the target native type and raise if it overflows. Either pick a wider
native type or keep working in `Integer`.

`Integer` is hashable for `Dict` and `Set` keys, and `stable_hash` gives a
reproducible APNH-64 hash across runs and releases. Neither arithmetic nor
hashing is constant-time, so don't use them for cryptography.

Next: [Exact fractions](rationals.md) — or see the
[Integer reference](../reference/integer.md) for roots, primes, factorization,
and combinatorics.
