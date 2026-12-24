"""Check Integer reductions against Python, then time paired builds on one CPU."""

import argparse
import csv
import random
import subprocess
import sys
from collections import defaultdict
from fractions import Fraction
from functools import cache
from pathlib import Path
from statistics import median

CASES = ("small", "bits52", "near62", "mixed", "wide", "reverse", "limits", "unsigned")


def inputs(i, kind):
    x = (i * 1471 + 151) % 65521 - 32760
    y = (i * 9227 + 43) % 65519 - 32759
    if kind == "bits52":
        return (x << 37) + 19, (y << 37) - 27
    if kind == "near62":
        return 2**62 + x, 2**62 + y
    if kind == "wide" or (kind == "mixed" and i % 101 == 0):
        return (x << 165) + 1, (y << 165) - 3
    if kind == "limits":
        return -(2**63), 2**63 - 1 if i % 4 < 3 else -(2**63)
    if kind == "unsigned":
        a = 2**64 - 1 - i
        return a, 0 if i % 2 else -a
    return x, y


@cache
def reference(n, kind):
    a, b = zip(*(inputs(i, kind) for i in range(n)))
    if kind == "reverse":
        a = a[::-1]
    total = sum(a)
    mean = Fraction(total, n)
    variance = Fraction(sum((n * x - total) ** 2 for x in a), n**3)
    return {
        "sum": [total],
        "dot": [sum(x * y for x, y in zip(a, b))],
        "mean_variance": [mean.numerator, mean.denominator, variance.numerator, variance.denominator],
    }


def sample(binary, n, kind, target_ns):
    output = subprocess.check_output([binary, str(n), kind, str(target_ns)], text=True)
    expected = reference(n, kind)
    times = {}
    for line in output.splitlines():
        op, ns, reps, *values = line.split()
        if op in times or list(map(int, values)) != expected[op]:
            raise ValueError(f"Invalid {op} for {binary}, {n}, {kind}: {line}")
        times[op] = int(ns) / int(reps)
    if times.keys() != expected.keys():
        raise ValueError(f"Missing output for {binary}, {n}, {kind}")
    return times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--rounds", type=int, default=15)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("Use a positive number of rounds.")
    builds = [args.before.resolve(), args.after.resolve()]
    for n in (1, 2, 3, 63, 64, 65, 127, 128, 129, 511, 16401):
        for kind in CASES:
            for binary in builds:
                sample(binary, n, kind, 1)

    rng = random.Random(581)
    cases = [(n, kind) for n in (16, 1024, 16384) for kind in CASES]
    times = defaultdict(list)
    for _ in range(args.rounds):
        rng.shuffle(cases)
        for n, kind in cases:
            for version in rng.sample((0, 1), 2):
                for op, ns in sample(builds[version], n, kind, 10_000_000).items():
                    times[n, kind, op, version].append(ns)

    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("length", "case", "operation", "before_us", "after_us", "speedup"))
    for n, kind in sorted(cases):
        for op in reference(n, kind):
            a, b = (times[n, kind, op, i] for i in (0, 1))
            ratio = median(x / y for x, y in zip(a, b))
            out.writerow((n, kind, op, round(median(a) / 1000, 3), round(median(b) / 1000, 3), round(ratio, 3)))


if __name__ == "__main__":
    main()
