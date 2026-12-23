"""Pair uninstrumented workers and require identical integral certificates."""

import argparse
import csv
import os
from pathlib import Path
import random
from statistics import median

from measure import SEED, cases, sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("trial", type=Path)
    parser.add_argument("--cpu", type=int, default=min(os.sched_getaffinity(0)))
    parser.add_argument("--output", type=Path, default=Path("build/storage/comparison"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    os.sched_setaffinity(0, {args.cpu})
    workers = (args.baseline.resolve(), args.trial.resolve())
    order = [c for c in cases() if c[1] == "simpson" and c[2] in (12, 40, 64, 80)]
    order.extend(("exp", rule, 40) for rule in ("fallback", "range", "few", "rare"))
    rng = random.Random(SEED)
    times = {case: [[], []] for case in order}
    proofs = {}
    for i in range(20):
        sample(workers[i % 2], ("exp", "simpson", 56), 50_000_000)
    with (args.output / "samples.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("round", "case", "method", "goal", "worker",
                         "solves", "elapsed_ns", "warm_kib", "peak_kib"))
        for i in range(8):
            rng.shuffle(order)
            for case in order:
                for index in (i % 2, 1 - i % 2):
                    proof, _, metrics = sample(workers[index], case, 20_000_000)
                    if proofs.setdefault(case, proof) != proof:
                        raise ValueError(f"Inconsistent certificates for {case}")
                    count, elapsed, _, _ = metrics
                    times[case][index].append(elapsed / count / 1000)
                    writer.writerow((i + 1, *case, ("baseline", "trial")[index], *metrics))
            stream.flush()
            print(f"Verified {len(order)} pairs in round {i + 1}", flush=True)
    with (args.output / "timing.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("case", "method", "goal", "baseline_us", "trial_us", "ratio"))
        for case, (old, new) in times.items():
            a, b = median(old), median(new)
            writer.writerow((*case, round(a, 3), round(b, 3), round(a / b, 3)))


if __name__ == "__main__":
    main()
