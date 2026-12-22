# Try and review the API

Start with a small calculation you already know the answer to. As you try APN
Mojo, jot down what you expected, what happened, and anywhere the API surprised
you—those concrete details make feedback immediately actionable.

## A 15-minute tour

1. Run the [first program](../index.md#first-program), tweak the inputs, and
   confirm saved copies stay untouched.
2. Test [integer division](../tutorial/integers.md#arithmetic-and-division) with
   negative numbers, then compare with exact [fractions](../tutorial/rationals.md).
3. Pick a [Float precision](../tutorial/floats.md) and compare string input
   (`Float("0.1")`) against native float input (`Float(Float64(0.1))`). Try
   [Complex](../tutorial/complex.md) or [Ball](../tutorial/balls.md) if your
   work uses them.
4. Try [batches and selections](../tutorial/batches.md): slice, mask, and run an
   overlapping assignment.
5. Trigger a checked [error](../tutorial/errors.md) and verify your original
   variable or batch wasn't modified.
6. Round-trip a value through [JSON](../tutorial/conversion.md), then test a
   tight `ConversionLimits` cap.
7. Adapt [counters and weighted totals](totals.md) to your own data.

## What to look for

| Area | Questions to ask |
|---|---|
| Construction | Is it obvious which inputs stay exact and which ones round? |
| Arithmetic | Are division rules, mixed-family return types, and precision rules predictable? |
| Batches | Is it clear which shapes broadcast and which updates mutate in place? |
| Errors | Does the error message tell you *why* it failed and how to fix it? |
| Interchange | Do text and JSON preserve the digits and metadata you need? |
| Everyday ergonomics | Can you write your math cleanly without worrying about storage internals? |

## Filing a bug or API suggestion

For a bug report, include:

- A minimal standalone Mojo program that reproduces the issue.
- What you expected vs. what printed or raised.
- Your compiler version (`pixi run --locked mojo --version`).
- Any relevant `FloatFormat`, `RoundingMode`, batch shape, or `ConversionLimits`.

For an API suggestion, show the call you wish you could write and what problem
it solves. Check [Support and limitations](status.md) first to see if it's a
known boundary.
