# Profiling fixed Gauss nodes with vmap

The [worker](node_profile.mojo) isolates integrand evaluation on [0, 1].
It builds symmetric pairs from certified Gauss cells, then passes the
same balls and the same explicit working precision to each scalar callback.
The scalar loop collects a list. The mapped version packs a dense batch
and calls the existing `vmap`. The comparison includes output storage on
both sides. The actual scalar integrator can accumulate immediately,
so the list benchmark favors batching. Neither timer includes table
decoding, an analytic proof, weighted summation or subdivision.

Each process verifies every output against its scalar counterpart,
including the representation of the midpoint and radius. The [driver](node_profile.py)
shuffles the jobs and alternates which method runs first across 11
rounds. Both methods use the same repetition count and CPU affinity
within a process. The [measurements](node_times.csv) list the median
of each time series and quartiles of the paired ratios. A ratio over
one favors mapping.

The [flat mapping kernel](../../../src/apn_mojo/batch/mapping.mojo)
uses the shared [parallel executor](../../../src/apn_mojo/batch/_parallel.mojo).
Its initial probe runs up to 16 evaluations sequentially. The executor
considers parallelizing the rest when the estimated time is at least
100 microseconds. A 16-node panel has no remaining work to distribute.

## Results

Keep the scalar path for inexpensive callbacks. Even with four workers,
the mapped version took more time on every exp and fifth-power case.
The error function was sufficiently expensive to benefit above 16 nodes.
These measurements concern node evaluation only.

| Integrand | Nodes | Working bits | Median speedup with 2 workers | Median speedup with 4 workers |
|---|---:|---:|---:|---:|
| exp | 24 | 128 | 0.895 | 0.889 |
| exp | 40 | 256 | 0.925 | 0.927 |
| x⁵ | 40 | 256 | 0.935 | 0.919 |
| erf | 16 | 96 | 0.996 | 0.998 |
| erf | 24 | 128 | 1.123 | 1.171 |
| erf | 32 | 193 | 1.284 | 1.444 |
| erf | 40 | 256 | 1.369 | 1.668 |

The next comparison should include the whole solve, with the original
order of summation and a single call budget. The executor can replay
one failing element to reconstruct the exception. A solver must allow
for this in the budget before submitting a batch.

## Reproduction

Choose four available logical CPUs on distinct physical cores. The
Linux x86-64 run used an Intel Core i9-9980HK and Mojo 1.3.0 (421b1046).

```sh
bash experiments/certified_calculus/gauss/run.sh 4 nodes 2 3 5
```

The comparison uses the first one, two or four CPUs for each paired
sample. All 429 pairs passed their representation checks. The runner
writes `build/gauss/node_times.csv`.
