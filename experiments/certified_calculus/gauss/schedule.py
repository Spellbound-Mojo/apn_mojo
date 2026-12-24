"""Compare public solvers at equal budgets, validating both witnesses independently."""

import argparse
from collections import defaultdict
import csv
from fractions import Fraction
from pathlib import Path
import subprocess

from measure import check
from policies import grid_requests


def requests():
    for _, name, goals, budget in grid_requests():
        for goal in goals:
            yield "grid", name, 0, 1, budget, goal
    # Cover every cost up to the largest compiled order plus two certificates.
    for name in ("exp", "complex", "scaled", "narrow", "loose", "pole", "cut"):
        for budget in range(4, 43):
            for goal in (8, 12, 16, 20, 24, 32, 40, 56, 64, 80, 96, 112, 128, 144, 155, 176, 202, 224):
                yield "short", name, 0, 1, budget, goal


def partitions():
    for name in ("exp", "scaled", "narrow", "loose", "cut", "pole"):
        half = (257, 512) if name in ("cut", "pole") else (1, 2)
        for n, d in ((1, 128), (1, 16), (1, 3), half, (2, 3), (15, 16), (127, 128)):
            label = "half" if (n, d) == half else "unequal"
            for budget in (13, 25, 33, 41, 49, 65, 81, 128, 256, 512):
                for goal in (8, 12, 24, 40, 56, 64, 72, 80, 96, 104, 112, 128, 144, 153, 176, 200):
                    yield label, name, n, d, budget, goal


def meshes():
    for name in ("exp", "scaled", "loose", "cut", "pole"):
        for cuts in ("1,2,3", "125,126,127", "1,64,127", "16,32,48,64,80,96,112", "1,2,4,8,16,32,64"):
            for budget in (25, 41, 65, 81, 129, 169, 256, 512):
                for goal in (8, 12, 24, 40, 56, 64, 80, 96, 112, 128, 144, 153):
                    yield "mesh", name, cuts, 128, budget, goal


def dense():
    for cuts in (1, 127, "1,2,3", "125,126,127", "1,2,4,8,16,32,64"):
        for name in ("exp", "scaled", "cut", "pole"):
            for budget in range(6, 86):
                for goal in (8, 16, 24, 28, 40, 56, 64, 80):
                    yield "dense", name, cuts, 128, budget, goal


def derivatives():
    for name in ("loose", "marginal", "exp", "scaled"):
        for budget in range(4, 43):
            for goal in range(4, 33):
                yield "derivative", name, 0, 1, budget, goal


def coverage():
    for name in ("pole", "reflected", "cut"):
        for cuts in (0, 1, 127, "1,2,3", "125,126,127", "1,2,4,8,16,32,64"):
            for budget in (*range(4, 101), 112, 128, 160, 192, 224, 256, 320, 384, 512):
                for goal in (8, 16, 40, 80):
                    yield "coverage", name, cuts, 128, budget, goal


def frontier():
    for cuts in (0, 1, 127):
        for name in ("pole", "reflected"):
            for goal in (8, 16, 40, 80):
                for budget in range(80, 181 if goal < 40 else 341, 2):
                    yield "frontier", name, cuts, 128, budget, goal


def validate(line, name, method, budget, goal):
    fields = line.split()
    if fields[0] == "gap":
        _, calls, bits, left, right = fields
        start = Fraction(1, 256) if name in ("cut", "pole", "reflected") else 0
        if (int(calls) != budget or int(bits) < max(32, goal + 16)
                or not start <= Fraction(left) < Fraction(right) <= 1):
            raise ValueError(line)
        return "gap", None, int(calls), int(bits)
    reference = {"narrow": "exp", "reflected": "pole"}.get(name, name)
    return check((reference, method, goal), fields, budget)


def results(binary, cases):
    groups = defaultdict(list)
    for label, name, n, d, budget, goal in cases:
        groups[label, name, n, d].append((budget, goal))
    for (label, name, n, d), jobs in groups.items():
        for offset in range(0, len(jobs), 64):
            part = jobs[offset:offset + 64]
            args = [str(x) for job in part for x in job]
            lines = subprocess.check_output([binary, name, str(n), str(d), *args],
                                            text=True, timeout=120).splitlines()
            if len(lines) != 2 * len(part):
                raise ValueError(f"Missing witnesses for {name}")
            for i, (budget, goal) in enumerate(part):
                for j, method in enumerate(("simpson", "range")):
                    row = label, name, n, d, method, budget, goal
                    line = lines[2*i + j]
                    yield row, validate(line, name, method, budget, goal), line


def compare(before, after):
    for (key, a, x), (other, b, y) in zip(before, after, strict=True):
        if key != other:
            raise ValueError((key, other))
        yield (*key, *a, *b, int(x != y))


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r[0], r[1]].append(r)
        groups[r[0], "all"].append(r)
    for key, items in groups.items():
        yield (*key, len(items), sum(r[-1] for r in items),
               sum(r[7] == "met" for r in items), sum(r[11] == "met" for r in items),
               sum(r[7] != "met" and r[11] == "met" for r in items),
               sum(r[7] == "met" and r[11] != "met" for r in items),
               sum(r[7] == "gap" for r in items), sum(r[11] == "gap" for r in items),
               sum(r[7] != "gap" and r[11] == "gap" for r in items),
               sum(r[9] for r in items), sum(r[13] for r in items))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("output", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--cuts", dest="cases", action="store_const", const=partitions,
                       help="Compare two initial pieces")
    group.add_argument("--meshes", dest="cases", action="store_const", const=meshes,
                       help="Compare four or eight initial pieces")
    group.add_argument("--dense", dest="cases", action="store_const", const=dense,
                       help="Check every budget from 6 through 85 on unequal pieces")
    group.add_argument("--derivatives", dest="cases", action="store_const", const=derivatives,
                       help="Exercise inexpensive Simpson alternatives to recovered orders")
    group.add_argument("--coverage", dest="cases", action="store_const", const=coverage,
                       help="Compare initial coverage and final accuracy near a pole and a branch cut")
    group.add_argument("--frontier", dest="cases", action="store_const", const=frontier,
                       help="Check a denser set of budgets around the first achieved pole goals")
    parser.set_defaults(cases=requests)
    args = parser.parse_args()
    cases = list(args.cases())
    rows = list(compare(results(args.before.resolve(), cases), results(args.after.resolve(), cases)))
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "requests.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("group", "case", "n", "d", "fallback", "budget", "goal",
                         "old_stop", "old_bits", "old_calls", "old_precision",
                         "new_stop", "new_bits", "new_calls", "new_precision", "changed"))
        writer.writerows(rows)
    with (args.output / "summary.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("group", "case", "requests", "changed", "old_met", "new_met",
                         "gained", "lost", "old_gaps", "new_gaps", "lost_cover", "old_calls", "new_calls"))
        for row in summarize(rows):
            writer.writerow(row)
            if row[1] == "all":
                print(*row)


if __name__ == "__main__":
    main()
