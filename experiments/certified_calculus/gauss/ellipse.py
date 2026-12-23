"""Compare a second Bernstein ellipse with the monitored fixed-ellipse rule."""

import argparse
import csv
from pathlib import Path

from limits import inspect
from plateau import TIGHT, radius
from retention import BUDGETS, GOALS


def workloads():
    for group, budgets in BUDGETS.items():
        for name, goals in GOALS.items():
            for budget in budgets:
                yield group, name, goals, budget
    for name in ("delayed", "late4", "late6", "late8"):
        yield "delayed", name, (128,), 65535
    for name, budgets in TIGHT.items():
        for budget in budgets:
            yield "tight", name, (128,), budget
    # Probe the spending thresholds and the first nearby successes. Some
    # budgets deliberately overlap the earlier series as independent controls.
    for budget in range(40, 48):
        yield "reserve", "exp", (153, 155), budget
    for budget in (385, 386, 387, 394, 395, 396):
        yield "reserve", "pole", (140,), budget
        yield "reserve", "cut", (154,), budget
    for budget in (420, 421, 422, 434, 435, 436):
        yield "reserve", "pole", (144,), budget
    for budget in (1023, 65535):
        yield "precision", "exp", (80, 159, 160, 180, 187, 188, 189, 190), budget


def compare(binary, name, goals, budget):
    fixed = inspect(binary, name, goals, budget=budget, patience=2)
    adaptive = inspect(binary, name, goals, budget=budget, patience=2, selection="expand")
    for (a, x, _), (b, y, counts) in zip(fixed, adaptive, strict=True):
        if a[:4] != b[:4] or a[5] != b[5] or a[3] != 40:
            raise ValueError("Mismatched comparison")
        if (a[6] == "met" and b[6] != "met") or (a[6] != "gap" and b[6] == "gap"):
            raise ValueError(f"Lost a completed goal or cover for {a}")
        if not counts.expansions and x != y:
            raise ValueError(f"Changed result without an expansion for {a}")
        if name == "exp" and a[2] == 155 and budget >= 46 and b[6] != "met":
            raise ValueError(f"Failed the target case for {b}")
        ratio = "" if a[6] == "gap" else float(radius(y) / radius(x))
        yield (*a[:3], budget, *a[6:9], *b[6:9], b[9], b[10] + counts.previews,
               counts.retained, counts.previews, counts.expansions, counts.upgrades, int(x == y), ratio)


def width_control(binary, wide_binary, output):
    """Vary stored cell width at fixed order, working precision and budget."""
    goals = (155, 187, 188, 189, 192)
    fixed = inspect(binary, "exp", goals, budget=65535, patience=2, selection="expand")
    wide = inspect(wide_binary, "exp", goals, budget=65535, patience=2, selection="expand")
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("case", "method", "goal", "precision", "stop_192", "bits_192",
                         "calls_192", "stop_256", "bits_256", "calls_256"))
        for (a, _, _), (b, _, _) in zip(fixed, wide, strict=True):
            if a[:3] != b[:3] or a[3:5] != (40, 192) or b[3:5] != (40, 256) or a[9] != b[9]:
                raise ValueError(f"Mismatched width control for {a}")
            if b[6] != "met":
                raise ValueError(f"Missed goal with the finer grid for {b}")
            writer.writerow((*a[:3], a[9], *a[6:9], *b[6:9]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--width-control", type=Path, metavar="WIDE_BINARY")
    args = parser.parse_args()
    if args.width_control:
        width_control(args.binary, args.width_control, args.output)
        raise SystemExit
    totals = {}
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("case", "method", "goal", "budget", "fixed_stop", "fixed_bits",
                         "fixed_calls", "expanded_stop", "expanded_bits", "expanded_calls",
                         "precision", "certificates", "retained", "previews", "expansions",
                         "upgrades", "same_witness", "radius_ratio", "group"))
        for group, name, goals, budget in workloads():
            for row in compare(args.binary, name, goals, budget):
                writer.writerow((*row, group))
                counts = totals.setdefault(group, [0, 0, 0])
                counts[0] += 1
                counts[1] += row[4] == "met"
                counts[2] += row[7] == "met"
    for group, (n, before, after) in totals.items():
        print(group, n, "pairs, goals met", before, "->", after)
