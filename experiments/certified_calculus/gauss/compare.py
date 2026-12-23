"""Use the existing independent witness checks and timing protocol."""

import argparse
import csv
import os
from pathlib import Path

from measure import run, sample


TABLES = {"28_128": "panels", "28_192": "panels_28_192",
          "40_128": "panels_40_128", "40_192": "panels_wide"}


def table_sample(binary, case, target_ns):
    name, table, goal = case
    return sample(binary.with_name(TABLES[table]), (name, "gauss_range", goal), target_ns)


def table_comparison(binary, folder):
    # Shuffle all four builds together at the same goal and working precision.
    names = ("exp", "pole", "cut", "endpoint")
    cases = [(name, table, 80) for name in names for table in TABLES]
    run(binary, folder, 9, 20, workloads=cases, sample_case=table_sample)
    with (folder / "results.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    for name in names:
        group = [r for r in rows if r["case"] == name]
        matched = {(r["achieved"], r["calls"], r["precision"]) for r in group}
        if len(matched) != 1 or any(r["stop"] != "met" for r in group):
            raise ValueError(f"Unmatched table controls for {name}")
        print(name, *(f"{r['method']} {r['median_us']} us" for r in group))


def workloads():
    # Common requested accuracies plus the integer-bit boundaries near
    # successive Gauss error bounds. Check observed bits before comparing.
    extra = {"exp": (25, 41, 57, 73), "fifth": (20, 36, 52, 68), "decay": (26, 42, 58)}
    for name, other in extra.items():
        for bits in sorted((12, 40, 64, 80) + other):
            for rule in ("simpson", "gauss"):
                yield name, rule, bits


def panel_workloads():
    # Include matched achieved bits for the pole at 23 and 39 bits.
    # At 80 bits count which methods meet the goal under the shared cap.
    for name, goals in (
        ("pole", (12, 23, 39, 40, 80)),
        ("cut", (12, 24, 40, 56, 80)),
        ("exp", (12, 40, 56)),
        ("complex", (12, 40, 56)),
        ("delayed", (12, 40, 56)),
        ("refused", (12, 40, 56)),
    ):
        for bits in goals:
            for rule in ("simpson", "single", "eager", "adaptive"):
                yield name, rule, bits


def fallback_workloads():
    for name, goals in (
        ("pole", (12, 40, 80, 91, 92)),
        ("cut", (12, 40, 80, 106, 107)),
        ("exp", (12, 80, 105, 106, 128)),
        ("delayed", (12, 40, 80)),
        ("refused", (12, 40, 56)),
        ("endpoint", (8, 40, 80)),
    ):
        baseline = "range" if name == "endpoint" else "adaptive"
        for bits in goals:
            yield name, baseline, bits
            yield name, "gauss_range", bits


def panel_report(folder, fallback=False):
    with (folder / "results.csv").open() as stream:
        rows = {(r["case"], r["method"], int(r["goal"])): r for r in csv.DictReader(stream)}
    for (name, rule, goal), row in rows.items():
        if not fallback and rule in ("adaptive", "eager") and row["stop"] != "met":
            raise ValueError(f"Missed panel goal for {name} at {goal} bits")
        if rule != ("gauss_range" if fallback else "adaptive"):
            continue
        other = ("range" if name == "endpoint" else "adaptive") if fallback else "simpson"
        baseline = rows[name, other, goal]
        print(name, goal, other, rule, "bits", baseline["achieved"], row["achieved"],
              "calls", baseline["calls"], row["calls"])


def report(folder):
    with (folder / "results.csv").open() as stream:
        rows = {(r["case"], r["method"], int(r["goal"])): r for r in csv.DictReader(stream)}
    for name, rule, goal in workloads():
        if rule != "gauss":
            continue
        a, b = rows[name, "simpson", goal], rows[name, rule, goal]
        if b["stop"] != "met" or int(b["calls"]) - 1 not in range(4, 29, 4):
            raise ValueError(f"Unexpected Gauss result for {name} at {goal} bits")
        if a["stop"] == "met" and a["achieved"] == b["achieved"] and a["precision"] == b["precision"]:
            print(name, goal, "matched bits", a["achieved"],
                  "times (us)", a["median_us"], b["median_us"],
                  "ratio", round(float(a["median_us"]) / float(b["median_us"]), 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--panels", action="store_true")
    mode.add_argument("--fallback", action="store_true")
    mode.add_argument("--tables", action="store_true")
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cpu", type=int, default=min(os.sched_getaffinity(0)))
    args = parser.parse_args()
    os.sched_setaffinity(0, {args.cpu})
    base = Path("build/gauss")
    if args.tables:
        table_comparison((args.worker or base / "panels").resolve(), args.output or base / "tables")
        raise SystemExit
    panel_mode = args.panels or args.fallback
    worker = args.worker or base / ("panels" if panel_mode else "worker")
    target = base / ("fallback" if args.fallback else "adaptive")
    folder = args.output or (target if panel_mode else base)
    cases = panel_workloads if args.panels else workloads
    if args.fallback:
        cases = fallback_workloads
    run(worker.resolve(), folder, 9, 20, workloads=cases())
    if panel_mode:
        panel_report(folder, args.fallback)
    else:
        report(folder)
