"""Check certified enclosures and compare paired single-core timings."""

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
    *(("decay", 64, p) for p in [53, 96, 128, 129, 160, 192, 256, 384, 512, 768, 1024, 1025, 2048]),
    ("decay", 1, 192),
    ("decay", 4, 192),
    ("exact", 64, 256),
    ("bounded", 1024, 256),
    *(("hyp", 1, p) for p in [53, 96, 128, 192, 256, 512]),
]


@cache
def reference(mode, n, p):
    if mode == "hyp":
        # 2F1(1, 1; 2; x) = sum x**k / (k+1). Bound all omitted terms
        # by replacing their denominators with the first omitted one.
        x = Fraction(5, 8)
        count = 2 * p + 32
        lo = sum(x**k / (k + 1) for k in range(count))
        return lo, lo + x**count / ((count + 1) * (1 - x))

    def endpoints(i):
        top = 1 << (p - 1)
        m = top + top // (2 + i % 19) + i * 479 % 4093
        shift = i * 67 % 13 - 6 - p
        if mode == "decay" and i % 2 == 0:
            shift -= i // 2
        mid = (-m if i % 7 < 3 else m) * Fraction(2)**shift
        radius = 0 if mode == "exact" else Fraction(2)**(shift - 2)
        return mid - radius, mid + radius

    lo = hi = Fraction(-3, 8)
    for i in range(n):
        products = [x * y for x in endpoints(2 * i) for y in endpoints(2 * i + 1)]
        lo += min(products)
        hi += max(products)
    return lo, hi


def trial(binary, case):
    args = [binary, *map(str, case), "10000000"]
    ns, reps, lower, upper = subprocess.check_output(args, text=True).split()
    a, b = Fraction(lower), Fraction(upper)
    lo, hi = reference(*case)
    if not a <= lo <= hi <= b:
        raise ValueError(f"{binary} failed to enclose {case}")
    return int(ns) / int(reps), b - a


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--rounds", type=int, default=11)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("Use a positive number of rounds.")
    builds = [args.before.resolve(), args.after.resolve()]
    rng = random.Random(418)
    times = defaultdict(list)
    widths = {}
    for _ in range(args.rounds):
        for case in rng.sample(CASES, len(CASES)):
            for v in rng.sample((0, 1), 2):
                ns, width = trial(builds[v], case)
                times[case, v].append(ns)
                if widths.setdefault((case, v), width) != width:
                    raise ValueError(f"Inconsistent width for {builds[v]} {case}")
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("mode", "length", "bits", "before_us", "after_us", "speedup", "width_after_over_before"))
    for case in CASES:
        a, b = (times[case, v] for v in (0, 1))
        ratio = median(x / y for x, y in zip(a, b))
        width = widths[case, 1] / widths[case, 0]
        out.writerow((*case, round(median(a) / 1000, 3), round(median(b) / 1000, 3),
                      round(ratio, 3), round(float(width), 6)))


if __name__ == "__main__":
    main()
