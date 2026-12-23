# Reusing an adaptive partition

Use this when you already need the first integral and expect another
function to need similar resolution in the same places. A constant
function with a 53-panel seed took 160 calls to do the work of four.
Keep this choice explicit.

The experimental [learn function](partitions.mojo) returns the ordinary
Simpson result and a list of exact interior cuts. Pass the list as
`breakpoints` to a new public solve on the same interval. The second
integral below is 7/6, while the first is 1/6.

```mojo
var source, cuts = learn[_fifth, _fourth_of_fifth](0, 1, abs_bits=20, max_evaluations=128)
var shifted = integrate[_shifted, _fourth_of_fifth](
    0, 1, abs_bits=20, max_evaluations=25, breakpoints=cuts,
)
```

The existing tree calls a private hook once at a successful nonempty
exit. The recorder visits leaves from left to right using an explicit
stack. It takes linear time and stack space proportional to tree height.
Only the last precision attempt contributes cuts. A trivial solve or an
unmet goal returns an empty list. No samples, derivative bounds, areas,
budgets or working precisions cross between solves. The caller must
still check the new result and meet the callback contracts.

The public solver validates the cuts, builds a balanced starting tree,
then continues adaptive refinement. It can encounter a gap if the new
budget cannot cover every piece. A seed can also miss a new feature
that requires additional refinement. The global radius test applies
throughout.

## Paired results

In the first two rows, learn on x⁵ and integrate 1 + x⁵ on [0, 1].
In the third, learn on 1/x² and integrate 1 + 1/x² on [1/256, 1].
The last row reuses the second row's cuts for the constant 1.
Both paths reached the target and contained the exact rational result
in all 44 pairs.

| New integrand | Goal in bits | Initial pieces with cuts | Fresh calls | Seeded calls | Median paired speedup |
|---|---:|---:|---:|---:|---:|
| 1 + x⁵ | 20 | 8 | 32 | 25 | 1.57× |
| 1 + x⁵ | 32 | 53 | 212 | 160 | 1.74× |
| 1 + 1/x² | 12 | 65 | 299 | 196 | 1.77× |
| 1 | 32 | 53 | 4 | 160 | 0.02× |

With finite Simpson evaluations, starting from one panel and bisecting
to N leaves takes four initial calls and four per split. Starting from
N pieces takes 2N + 1 point samples and N derivative evaluations.
The pole example also saves early attempts that required fallback.

The [worker](partition_profile.mojo) excludes the preceding integral
and extraction from both timers. Each timed solve includes breakpoint
validation, tree construction, callbacks and certification. The
[driver](partition_profile.py) alternates which method runs first over
11 processes pinned to one CPU. See [times and quartiles](partition_times.csv).
Measurements used Mojo 1.3.0 on Linux x86-64, Intel Core i9-9980HK.

## Reproduction

Run from the repository root and choose an available logical CPU.

```sh
dir=experiments/certified_calculus
mkdir -p build
pixi run --locked mojo run --fp-mode=contract=off -I src "$dir/partitions.mojo"
pixi run --locked mojo build -O3 --fp-mode=contract=off -I src -I "$dir" -I "$dir/gauss" \
    "$dir/partition_profile.mojo" -o build/partition_profile
python3 "$dir/partition_profile.py" build/partition_profile --cpu 4
```
