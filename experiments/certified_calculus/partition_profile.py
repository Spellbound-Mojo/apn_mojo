"""Summarize paired Simpson solves with and without a learned partition."""

import argparse
import csv
import os
from pathlib import Path
from statistics import median, quantiles
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--cpu", type=int, required=True)
    args = parser.parse_args()
    os.sched_setaffinity(0, {args.cpu})
    samples = {}
    for i in range(11):
        output = subprocess.check_output([args.binary.resolve(), str(i)], text=True, timeout=60)
        for line in output.splitlines():
            name, bits, pieces, cold, seeded, count, direct, replay = line.split()
            key = (name, bits, pieces, cold, seeded)
            n, a, b = int(count), int(direct), int(replay)
            if min(a, b, n) <= 0:
                raise ValueError(line)
            samples.setdefault(key, []).append((a/n/1000, b/n/1000, a/b))
    if len(samples) != 4 or any(len(v) != 11 for v in samples.values()):
        raise ValueError("Missing or inconsistent partition sizes or call counts")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("case", "bits", "panels", "fresh_calls", "seeded_calls", "fresh_us",
                     "seeded_us", "q1_speedup", "median_speedup", "q3_speedup"))
    for key, values in samples.items():
        fresh, seeded, ratios = zip(*values)
        times = median(fresh), median(seeded), *quantiles(ratios, n=4, method="inclusive")
        writer.writerow((*key, *(round(x, 3) for x in times)))


if __name__ == "__main__":
    main()
