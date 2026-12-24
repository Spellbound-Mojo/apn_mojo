"""Compare matched builds on exact dyadic inputs with one independent rounding."""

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

CASES = [
    (16, 53, 3, "direct"),
    (16, 128, 3, "direct"),
    (1024, 24, 3, "direct"),
    (1024, 53, 3, "direct"),
    (1024, 53, 3, "reverse"),
    (1024, 53, 240, "direct"),
    (1024, 63, 0, "direct"),
    (1024, 64, 3, "direct"),
    (1024, 128, 3, "direct"),
    (1024, 257, 3, "direct"),
    (4096, 53, 3, "direct"),
    (4096, 128, 3, "direct"),
]


def rounded(x, bits, spread):
    skip = max(0, abs(x).bit_length() - bits)
    top, rest = divmod(abs(x), 1 << skip)
    if 2 * rest > 1 << skip or (2 * rest == 1 << skip and top % 2):
        top += 1
    return Fraction((-top if x < 0 else top) << skip, 1 << (2 * (bits + spread)))


@cache
def reference(n, bits, spread, view):
    def value(i):
        top = 1 << (bits - 1)
        m = top + top // (2 + i % 19) + i * 479 % 4093
        return (-m if i % 7 < 3 else m) << (i * 67 % (2 * spread + 1))

    ac = bd = ad = bc = 0
    for i in range(n):
        j = n - 1 - i if view == "reverse" else i
        a, b = value(4 * i), value(4 * i + 2)
        c, d = value(4 * j + 1), value(4 * j + 3)
        ac += a * c
        bd += b * d
        ad += a * d
        bc += b * c
    exact = {"dot": (ac,), "complex": (ac - bd, ad + bc), "vdot": (ac + bd, ad - bc)}
    return {op: [rounded(x, bits, spread) for x in pair] for op, pair in exact.items()}


def trial(binary, case, target):
    n, bits, spread, view = case
    output = subprocess.check_output([binary, str(n), str(bits), str(spread), str(target), view], text=True)
    expected = reference(*case)
    times = {}
    for line in output.splitlines():
        op, ns, reps, *fields = line.split()
        if op in times or list(map(Fraction, fields)) != expected[op]:
            raise ValueError(f"Invalid {op} for {binary} {case}: {line}")
        times[op] = int(ns) / int(reps)
    if times.keys() != expected.keys():
        raise ValueError(f"Missing witness from {binary} for {case}")
    return times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--rounds", type=int, default=11)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("Use a positive number of rounds.")
    builds = [args.before.resolve(), args.after.resolve()]
    rng = random.Random(391)
    times = defaultdict(list)
    for _ in range(args.rounds):
        for case in rng.sample(CASES, len(CASES)):
            for version in rng.sample((0, 1), 2):
                for op, ns in trial(builds[version], case, 10_000_000).items():
                    times[case, op, version].append(ns)
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("length", "bits", "spread", "layout", "op", "before_us", "after_us", "speedup"))
    for case in CASES:
        for op in reference(*case):
            a, b = (times[case, op, i] for i in (0, 1))
            ratio = median(x / y for x, y in zip(a, b))
            out.writerow((*case, op, round(median(a) / 1000, 3), round(median(b) / 1000, 3), round(ratio, 3)))


if __name__ == "__main__":
    main()
