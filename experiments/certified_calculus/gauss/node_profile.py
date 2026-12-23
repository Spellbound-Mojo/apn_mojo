"""Time repeated evaluation of fixed Gauss nodes, checking all mapped outputs."""

import argparse
import csv
import os
from pathlib import Path
import random
from statistics import median, quantiles
import subprocess

from measure import SEED


CASES = {"exp": ((12, 72), (16, 96), (24, 128), (28, 169), (32, 193), (40, 256)),
         "fifth": ((16, 96), (24, 128), (40, 256)),
         "erf": ((16, 96), (24, 128), (32, 193), (40, 256))}


def compare(binary, cpus, rounds):
    rng = random.Random(SEED)
    jobs = [(name, n, bits, workers) for name, sizes in CASES.items()
            for n, bits in sizes for workers in (1, 2, 4)]
    times = {job: [] for job in jobs}
    for trial in range(rounds):
        rng.shuffle(jobs)
        for job in jobs:
            os.sched_setaffinity(0, cpus[:job[3]])
            output = subprocess.check_output([binary, *map(str, job), str(trial)], timeout=60)
            count, direct, mapped = map(int, output.split())
            if min(count, direct, mapped) <= 0:
                raise ValueError(f"Invalid timing for {job}")
            times[job].append((direct / count / 1000, mapped / count / 1000, direct / mapped))
    for job, values in times.items():
        direct, mapped, ratios = zip(*values)
        q1, mid, q3 = quantiles(ratios, n=4, method="inclusive")
        yield (*job, round(median(direct), 3), round(median(mapped), 3),
               round(q1, 3), round(mid, 3), round(q3, 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cpus", type=int, nargs=4, required=True)
    parser.add_argument("--rounds", type=int, default=11)
    args = parser.parse_args()
    if len(set(args.cpus)) != 4 or args.rounds < 3:
        parser.error("Use four distinct logical CPUs and at least three rounds.")
    with args.output.open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(("case", "nodes", "precision", "workers", "scalar_us", "mapped_us",
                         "q1_speedup", "median_speedup", "q3_speedup"))
        writer.writerows(compare(args.binary.resolve(), args.cpus, args.rounds))
