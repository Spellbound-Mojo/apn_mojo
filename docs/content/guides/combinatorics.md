# Exact combinatorics

Factorials and binomial coefficients blow past 64-bit integers fast: `20!` fits
in `Int64`, but `21!` already overflows. APN Mojo's combinatorial functions
return exact [`Integer`](../reference/integer.md) values and accept native
integers or arbitrary-width integer literals:

- `factorial(n)` computes $n!$ (permutations of $n$ distinct items).
- `comb(N, k)` computes $\binom{N}{k}$ (like `scipy.special.comb(..., exact=True)`),
  and `comb(N, k, repetition=True)` counts multisets of $k$ items from $N$ kinds.
- `factorial2(n)` computes the double factorial $n!! = n(n - 2)\cdots$ (for
  example, `factorial2(9)` counts pairings of 10 distinct items).

<!-- example: docs/examples/combinatorics.mojo -->

## Exact division and boundaries

Use `div_exact(a, b)` whenever a formula must divide evenly—it raises if the
divisor is zero or leaves a remainder, catching algebraic bugs immediately. Use
`//` for floor division, or `div_rem_floor` / `div_rem_trunc` / `div_rem_euclid`
when you need both quotient and remainder.

Both factorial functions require `n >= 0` and return `1` for `0`. Matching
SciPy, `comb(N, k)` returns `0` whenever `k < 0` or `k > N`.

Map combinatorial functions across batches with `vmap` (sharing scalar arguments
automatically), or see the [Integer reference](../reference/integer.md) for
related number-theory tools.
