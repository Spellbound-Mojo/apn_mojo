# Counters and weighted totals

`Batch[Integer]` lets running counts and weighted totals grow far beyond 64-bit
limits without overflow. This example loads readings, clamps negative values,
keeps a snapshot, and computes an exact weighted total:

<!-- example: docs/examples/totals.mojo -->

## Pick the right batch operation

- **`sum(counters)`** computes the exact integer total.
- **`dot(counters, weights)`** sums pairwise products without allocating an
  intermediate product batch (vectors must have the same length).
- **`axpy(a, x, y)`** computes `a * x + y` for a scalar integer `a` and
  matching vectors without building a separate scaled batch.
- **`to_json()`** saves values in versioned JSON for lossless reload.

Both `dot` and `axpy` leave their inputs unchanged and work on strided or
reversed views. Remember that a snapshot keeps its backing buffer alive, so drop
old snapshots when processing long streams.
