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

## Complete solves

The [full solver comparison](batch_panels.mojo) keeps the tree, selection
policy, grid promotion and pairwise summation order fixed. With the
optional `batch_nodes` specialization, the rule materializes points only
above 16 nodes and only if the budget allows one extra callback. The
shared executor can replay one failing node to report its exception.
A successful batch spends exactly the node count. If any result is
nonfinite, all nodes have already been evaluated and charged. Streaming
can abandon such a panel earlier. Keep streaming for cheap callbacks,
side effects, or likely domain failures. Mapping requires deterministic,
thread-safe callbacks that are valid on all the points.

For erf, the certificate checks the enclosing rectangle for |z| ≤ 5
and |Im z| ≤ 2. The identity
`erf(z) = 2 z / sqrt(pi) ∫₀¹ exp(−s² z²) ds` gives the bound
`10 exp(4) < 1024`. The [independent reference](../measure.py)
integrates the alternating series on [0, 1] and bounds π via Machin's
formula. Exp uses a rational factorial series. The [driver](batch_panels.py)
checks the reference and compares the complete printed proof across both
methods and all 11 rounds. All 220 samples met the goal with matching
endpoints, precision and callback count.

Four workers cut the median time for the 202-bit erf integral by 32%.
Exp saw no material benefit. The [full measurements](batch_times.csv)
include both controls at 80 bits where the two paths stream 16 nodes.

| Integrand | Goal in bits | Nodes | Scalar ms | Mapped ms | Speedup |
|---|---:|---:|---:|---:|---:|
| exp | 202 | 36 | 3.872 | 3.901 | 0.99× |
| erf | 112 | 24 | 7.390 | 6.396 | 1.16× |
| erf | 155 | 32 | 10.888 | 8.183 | 1.33× |
| erf | 177 | 32 | 12.500 | 9.526 | 1.31× |
| erf | 202 | 40 | 16.233 | 11.109 | 1.46× |

Compare timings within this run. The host frequency varied across
experiments. CPU 4 reported about 1.0–1.4 GHz during this run.
Each method used a fresh process in each randomized round.

## Reproduction

Choose four available logical CPUs on distinct physical cores. The
Linux x86-64 run used an Intel Core i9-9980HK and Mojo 1.3.0 (421b1046).

```sh
bash experiments/certified_calculus/gauss/run.sh 4 nodes 2 3 5
bash experiments/certified_calculus/gauss/run.sh 4 batch 2 3 5
```

The node comparison uses the first one, two or four CPUs for each paired
sample. All 429 pairs passed their representation checks. The runner
writes `build/gauss/node_times.csv`. The full solver comparison uses
all four CPUs and writes `build/gauss/batch/results.csv`.
