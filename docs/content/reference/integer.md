# apn_mojo.integer

Exact signed integers of any size, with three division conventions, roots,
modular arithmetic, primality testing, factorization, and combinatorics. Start
with the [Integer tutorial](../tutorial/integers.md) if you are new to the type.

```text
from apn_mojo import Integer, gcd, lcm, isqrt, is_prime, factor
from apn_mojo import integer  # single-family functions for vmap / lift
```

## Quick lookup

| What you want to do | Use |
|---|---|
| **Create & convert integers** | [`Integer`](#Integer) (`parse`, `from_bytes`, `to_bytes`, `to_string`, `to_json`, `to_native_exact`) |
| **Quotient & remainder together** | [`div_rem_floor`](#div_rem_floor), [`div_rem_trunc`](#div_rem_trunc), [`div_rem_euclid`](#div_rem_euclid), [`div_exact`](#div_exact) |
| **Exact integer roots & powers** | [`isqrt`](#isqrt), [`iroot`](#iroot), [`iroot_exact`](#iroot_exact), [`perfect_power`](#perfect_power) |
| **Modular arithmetic** | [`pow_mod`](#pow_mod), [`inverse_mod`](#inverse_mod), [`jacobi`](#jacobi) |
| **Primes & factorization** | [`is_prime`](#is_prime), [`factor`](#factor), [`trial_division`](#trial_division), [`remove_factor`](#remove_factor), [`primes_below`](#primes_below), [`next_prime`](#next_prime) |
| **Factorization types & budgets** | [`Factorization`](#Factorization), [`FactorTerm`](#FactorTerm), [`FactorBudget`](#FactorBudget), [`TrialDivision`](#TrialDivision) |
| **Combinatorics & divisors** | [`gcd`](#gcd), [`lcm`](#lcm), [`factorial`](#factorial), [`factorial2`](#factorial2), [`comb`](#comb) |

## Operators & family mixing

- **Exactness:** `+`, `-`, `*`, `//`, `%`, `**` (nonnegative exponents), and
  two's-complement bit ops (`&`, `|`, `^`, `~`, `<<`, `>>`) never silently wrap.
- **Division:** `/` always returns an exact `Rational` (`Integer(7) / 3` is
  `7/3`). Use `//` for floor division, or `div_rem_floor`, `div_rem_trunc`, and
  `div_rem_euclid` when you need both quotient and remainder (standard `divmod`
  is not supported). For negative exponents, use
  [`pow_rational`](rational.md#pow_rational).
- **Mixing types:** Mixing `Integer` with native integers (up to 64 bits) or
  arbitrary-width integer literals stays exact. Mixing with `Rational` gives a
  `Rational`; mixing with `Float` or a typed native float gives a rounded
  `Float`.
- **Comparisons:** Put the `Integer` on the left when comparing with a typed
  native number (`value > n`), or wrap the native number explicitly.
- **Variable types stay fixed:** You cannot store a fraction in an `Integer`
  with `/=`. Start with a `Rational` variable, or convert back with
  `to_integer_exact()` when a fraction is guaranteed to be whole.
- **Not cryptographic:** Arithmetic and hashes are not constant-time and make no
  side-channel guarantees.

## Text and bytes

`Integer(text, base=...)` and `to_string(base)` support bases 2 through 36.
Power-of-two bases convert in linear time; other bases convert in quadratic time
(see [Exact text](../architecture/conversion.md#exact-text)).

For binary data, `to_bytes()` returns the magnitude in base 256 (little-endian
by default, or `big_endian=True`; zero has zero bytes), and
`Integer.from_bytes(data, negative=...)` rebuilds it. Read the sign with
`sign()`.

## Number theory

`is_prime` is deterministic below $2^{64}$ and uses Baillie–PSW above that.
`primes_below(bound)` uses a segmented sieve, and `next_prime(n)` finds the
smallest prime strictly above `n`.

`factor(n)` tries trial division up to `FactorBudget.trial_bound`, checks for
perfect powers, and then runs Pollard–Brent rho up to `rho_iterations` steps
(default $2^{24}$). Any factor it cannot split within the budget is returned
with `is_prime = False`, making `is_complete()` false—a composite is never
labeled prime.

<!-- example: docs/examples/number_theory.mojo -->

## Functions on batches

Pass single-family functions from `apn_mojo.integer` to [`vmap`](batch.md#mapping-functions):
for example, `vmap[integer.gcd]()(values, 12)` shares the scalar divisor, and
`vmap[integer.div_rem_floor]()(a, b)` returns quotient and remainder batches.

<!-- example: docs/examples/functions.mojo -->

See [Exact combinatorics](../guides/combinatorics.md) and
[Counters and weighted totals](../guides/totals.md) for practical examples.

## A tour of Integer

This runnable program walks through text, JSON, conversion limits, division
conventions, number theory, and batch updates:

<!-- example: docs/examples/integer_tour.mojo -->

<!-- api: integer -->
