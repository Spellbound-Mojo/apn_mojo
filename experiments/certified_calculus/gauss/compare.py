"""Use the existing independent witness checks and timing protocol."""

import argparse
import csv
from functools import partial
import os
from pathlib import Path

from measure import run, sample


TABLES = {"28_128": "panels", "28_192": "panels_28_192",
          "40_128": "panels_40_128", "40_192": "panels_wide"}


def table_sample(binary, case, target_ns):
    name, table, goal = case
    worker = binary if table == "dual" else binary.with_name(TABLES[table])
    return sample(worker, (name, "gauss_range", goal), target_ns)


def table_comparison(binary, folder, selection=False):
    # Interleave the builds and match each comparison at the same goal.
    names = ("exp", "pole", "cut", "endpoint")
    grids = {80: TABLES}
    if selection:
        grids = {80: ("40_128", "dual", "40_192"), 128: ("40_192", "dual")}
    cases = [(name, table, goal) for goal, tables in grids.items() for name in names for table in tables]
    run(binary, folder, 9, 20, workloads=cases, sample_case=table_sample)
    with (folder / "results.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    for goal, tables in grids.items():
        for name in names:
            group = [r for r in rows if r["case"] == name and int(r["goal"]) == goal]
            matched = {(r["achieved"], r["calls"], r["precision"]) for r in group}
            if len(group) != len(tables) or len(matched) != 1 or any(r["stop"] != "met" for r in group):
                raise ValueError(f"Unmatched table controls for {name} at {goal} bits")
            print(name, goal, *(f"{r['method']} {r['median_us']} us" for r in group))


def workloads():
    # Common requested accuracies plus the integer-bit boundaries near
    # successive Gauss error bounds. Check observed bits before comparing.
    extra = {"exp": (25, 41, 57, 73), "fifth": (20, 36, 52, 68), "decay": (26, 42, 58)}
    for name, other in extra.items():
        for bits in sorted((12, 40, 64, 80) + other):
            for rule in ("simpson", "gauss"):
                yield name, rule, bits


def retention_workloads():
    for name, goals in (("exp", (80, 153, 154, 155)), ("pole", (136, 140, 144)), ("cut", (155,))):
        for goal in goals:
            for method in ("adaptive", "retain", "gauss_range", "retain_range"):
                yield name, method, goal


def plateau_workloads(ellipse=False):
    methods = ("monitor_range", "ellipse_range") if ellipse else ("retain_range", "monitor_range")
    targets = {"exp": (154, 155), "pole": (144, 152), "cut": (155,)}
    if ellipse:
        targets["exp"] = (80, 153, 154, 155, 192)
        targets["cut"] = (154, 155)
    for name, goals in targets.items():
        for goal in goals:
            for method in methods:
                yield name, method, goal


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
    mode.add_argument("--selection", action="store_true")
    mode.add_argument("--retention", action="store_true")
    mode.add_argument("--plateau", action="store_true")
    mode.add_argument("--ellipse", action="store_true")
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cpu", type=int, default=min(os.sched_getaffinity(0)))
    args = parser.parse_args()
    os.sched_setaffinity(0, {args.cpu})
    base = Path("build/gauss")
    if args.plateau or args.ellipse:
        worker = (args.worker or base / "ret_panels").resolve()
        target = base / ("ellipse" if args.ellipse else "plateau")
        run(worker, args.output or target, 9, 20, workloads=plateau_workloads(args.ellipse))
        raise SystemExit
    if args.retention:
        worker = (args.worker or base / "ret_panels").resolve()
        run(worker, args.output or base / "retention", 9, 20, workloads=retention_workloads(),
            sample_case=partial(sample, budget=1023))
        raise SystemExit
    if args.tables or args.selection:
        worker = args.worker or base / ("panels_dual" if args.selection else "panels")
        folder = args.output or base / ("selection" if args.selection else "tables")
        table_comparison(worker.resolve(), folder, args.selection)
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
