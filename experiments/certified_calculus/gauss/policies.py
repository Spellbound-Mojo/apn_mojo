"""Cross ellipse selection and truncation bounds on identical certified requests."""

import argparse
from collections import defaultdict
import csv
import os
from pathlib import Path

from ellipse import workloads as ellipse_workloads
from grids import COMMON, EXTRA, write
from limits import inspect
from measure import BUDGET, run
from plateau import radius


POLICIES = {
    "expand": "ellipse_range",
    "cost": "cost_range",
    "tight-first": "tight_first_range",
    "tight-cost": "tight_cost_range",
    "guarded": "guarded_range",
}
TIMED = {
    "exp": (40, 56, 80, 112, 128, 153, 154, 155, 160),
    "complex": (56, 80, 128, 153),
    "scaled": (96, 112, 128),
    "pole": (144, 152),
    "cut": (155,),
}
GRID_POLICIES = {"guarded": "guarded_range", "deferred": "deferred_range"}
GRID_TIMED = {
    "exp": (80, 112, 113, 114, 115, 128, 176, 177, 178, 179, 192),
    "complex": (112, 177),
    "scaled": (96, 112, 128),
    "pole": (152,),
    "cut": (155,),
}


def requests():
    yield from ellipse_workloads()
    for budget in range(22, 32):
        yield "reserve", "exp", (80,), budget
    for name, goals in TIMED.items():
        yield "timed", name, goals, BUDGET
    for name in ("exp", "complex", "scaled"):
        yield "smooth", name, range(32, 161), 1023


def grid_requests():
    for group, name, goals, budget in requests():
        if group != "timed":
            yield group, name, goals, budget
    for name, goals in GRID_TIMED.items():
        yield "timed", name, goals, BUDGET
    boundaries = set(range(110, 122)) | set(range(174, 186))
    for name, extra in EXTRA.items():
        yield "boundary", name, sorted(set(COMMON + extra) | boundaries), 4095
    for budget in (25, 26, 27, 29, 30, 33, 34, 35, 37, 38, 39):
        yield "threshold", "exp", (112, 113, 176, 177, 178, 179), budget


def sweep(binary, workloads, policies):
    for group, name, goals, budget in workloads:
        trials = [inspect(binary, name, goals, budget=budget, patience=2, selection=policy)
                  for policy in policies]
        for results in zip(*trials, strict=True):
            base, witness, _ = results[0]
            for policy, (row, proof, counts) in zip(policies, results, strict=True):
                if row[:4] != base[:4] or row[3] != 40 or row[5] != budget:
                    raise ValueError(f"Mismatched requests for {row}")
                lost_cover = base[6] != "gap" and row[6] == "gap"
                lost_goal = base[6] == "met" and row[6] != "met"
                if policy in ("cost", "guarded", "deferred") and (lost_cover or lost_goal):
                    raise ValueError(f"{policy} lost a goal or cover on {row}")
                if policy == "deferred" and (row[6] != base[6] or row[8:10] != base[8:10]):
                    raise ValueError(f"Grid alone changed stop, calls or precision on {row}")
                ratio = "" if "gap" in (base[6], row[6]) else round(float(radius(proof) / radius(witness)), 9)
                yield (group, *row[:3], budget, policy, *row[6:10], row[4], row[10] + counts.previews,
                       counts.expansions, counts.upgrades, ratio, int(lost_cover), int(lost_goal))


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row[0], row[5]].append(row)
        groups["all", row[5]].append(row)
    for (group, policy), results in groups.items():
        yield (group, policy, len(results), sum(r[6] == "met" for r in results),
               sum(r[6] == "gap" for r in results), sum(r[-2] for r in results),
               sum(r[-1] for r in results), sum(r[8] for r in results), sum(r[11] for r in results))


def timings(binary, output, rows, policies):
    cases = {(r[1], policies[r[5]], r[3]): tuple(map(str, r[6:10]))
             for r in rows if r[0] == "timed" and r[2] == "gauss_range"}
    run(binary, output, 11, 20, workloads=cases)
    with (output / "results.csv").open() as stream:
        for r in csv.DictReader(stream):
            key = (r["case"], r["method"], int(r["goal"]))
            if cases.pop(key) != tuple(r[k] for k in ("stop", "achieved", "calls", "precision")):
                raise ValueError(f"Timing and sweep disagree for {key}")
    if cases:
        raise ValueError(f"Missing measurements for {list(cases)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--cpu", type=int, default=min(os.sched_getaffinity(0)))
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--delay-grid", action="store_true")
    args = parser.parse_args()
    os.sched_setaffinity(0, {args.cpu})
    base = args.folder.resolve()
    if args.delay_grid:
        policies, workloads = GRID_POLICIES, grid_requests()
        limits, panels = base / "triple/limits", base / "triple/panels"
        study, summary = "promotion", "promotion_summary"
    else:
        policies, workloads = POLICIES, requests()
        limits, panels = base / "limits_dual", base / "ret_panels"
        study, summary = "policies", "policy_summary"
    rows = list(sweep(limits, workloads, policies))
    write(base / f"{study}.csv", ("group", "case", "method", "goal", "budget", "policy", "stop",
                                  "bits", "calls", "precision", "grid", "certificates", "expansions",
                                  "upgrades", "radius_ratio", "lost_cover", "lost_goal"), rows)
    totals = list(summarize(rows))
    write(base / f"{summary}.csv", ("group", "policy", "requests", "met", "gaps", "lost_cover",
                                        "lost_goal", "calls", "certificates"), totals)
    for group, policy, n, met, gaps, covers, lost, calls, proofs in totals:
        if group == "all":
            print(policy, n, "checked,", met, "met,", covers, "lost cover,", lost, "lost goals,",
                  calls, "calls,", proofs, "certificates", flush=True)
    if not args.check_only:
        timings(panels, base / study, rows, policies)
