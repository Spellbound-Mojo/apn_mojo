"""Compare stopping policies against uninterrupted panel retention."""

import argparse
import csv
from fractions import Fraction
from pathlib import Path

from limits import inspect
from retention import BUDGETS, GOALS


# Include the first range-only completion and its immediate neighbors.
TIGHT = {
    "late6": (4839, 5013, 5014, 5015, 5150, 5500),
    "late8": (15028, 18000, 20181, 20182, 20183, 20184, 21000, 25000),
}


def radius(witness):
    _, _, _, lo, hi = witness.split()
    return (Fraction(hi) - Fraction(lo)) / 2


def compare(binary, name, targets, budget, *, preview=True):
    baseline = inspect(binary, name, targets, budget=budget, keep=True)
    monitored = inspect(binary, name, targets, budget=budget, patience=2, lookahead=preview)
    for (a, x, _), (b, y, stats) in zip(baseline, monitored, strict=True):
        if a[:4] != b[:4] or a[5] != b[5] or a[3] != 40:
            raise ValueError("Mismatched comparison")
        if preview:
            if a[6] == "met" and b[6] != "met" or a[6] != "gap" and b[6] == "gap":
                raise ValueError(f"Lost a completed goal or cover for {a}")
            if a[7] is not None and b[7] < a[7]:
                raise ValueError(f"Lost absolute accuracy for {a}")
            if not stats.previews and x != y:
                raise ValueError(f"Changed result without a preview for {a}")
        ratio = "" if a[6] == "gap" else round(float(radius(y) / radius(x)), 9)
        yield (*a[:3], budget, *a[6:9], *b[6:9], stats.retained, stats.previews, int(x == y), ratio)


def study(binary):
    for group, budgets in BUDGETS.items():
        for name, targets in GOALS.items():
            for budget in budgets:
                for pair in compare(binary, name, targets, budget):
                    yield (*pair, group)
    for name in ("delayed", "late4", "late6", "late8"):
        for preview in (False, True):
            for pair in compare(binary, name, (128,), 65535, preview=preview):
                yield (*pair, "preview" if preview else "blind")
    for name, budgets in TIGHT.items():
        for budget in budgets:
            for pair in compare(binary, name, (128,), budget):
                yield (*pair, "tight")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("case", "method", "goal", "budget", "baseline_stop", "baseline_bits",
                         "baseline_calls", "monitor_stop", "monitor_bits", "monitor_calls",
                         "retained", "previews", "same_witness", "radius_ratio", "group"))
        rows = list(study(args.binary))
        writer.writerows(rows)
    for group in (*BUDGETS, "blind", "preview", "tight"):
        pairs = [r for r in rows if r[-1] == group]
        print(group, len(pairs), "pairs, goals met",
              sum(r[4] == "met" for r in pairs), "->", sum(r[7] == "met" for r in pairs),
              "plateaus", sum(r[7] == "plateau" for r in pairs))
