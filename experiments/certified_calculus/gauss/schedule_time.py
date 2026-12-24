"""Time the public scheduler with independently checked accuracy on both builds."""

import argparse
import csv
import os
from pathlib import Path
from statistics import quantiles
from typing import NamedTuple

from measure import run, sample


class Request(NamedTuple):
    case: str
    fallback: str
    goal: int
    budget: int
    cuts: str = "0"
    old_budget: int | None = None


# The last group needs a larger baseline budget to meet the same goal.
# The other pairs use identical inputs. Cuts are exact multiples of 1/128.
GEOMETRIC = "1,2,4,8,16,32,64"
CASES = {
    "whole": [
        Request("exp", "range", 8, 5),
        Request("exp", "simpson", 112, 33),
        Request("exp", "range", 112, 512),
        Request("complex", "range", 80, 512),
        Request("pole", "range", 80, 512),
        Request("cut", "simpson", 80, 512),
    ],
    "loose_bound": [
        Request("loose", "simpson", goal, 33) for goal in (8, 12, 16, 20, 24)
    ] + [Request("marginal", "simpson", goal, 40) for goal in (16, 24)],
    "tight_simpson": [
        Request("loose", "simpson", goal, 27) for goal in (8, 12, 16, 20)
    ],
    "pieces": [
        Request("exp", "range", 40, 256, "64"),
        Request("exp", "simpson", 153, 128, "1"),
        Request("exp", "range", 8, 25, "1,2,3"),
        Request("exp", "simpson", 40, 256, "1,2,3"),
        Request("exp", "range", 24, 65, "125,126,127"),
        Request("cut", "simpson", 40, 129, GEOMETRIC),
        Request("pole", "range", 40, 512, GEOMETRIC),
        Request("scaled", "range", 8, 512, "1,2,3"),
        Request("loose", "simpson", 8, 41, "125,126,127"),
    ],
    "different_caps": [
        Request("exp", "simpson", 112, 32, old_budget=33),
        Request("complex", "range", 80, 19, old_budget=25),
        Request("loose", "simpson", 40, 31, old_budget=41),
    ],
}


def compare(before, after, output, repeats, target_ms):
    jobs = {}
    for group, requests in CASES.items():
        for i, job in enumerate(requests):
            for version, binary in (("old", before), ("new", after)):
                budget = job.old_budget if version == "old" and job.old_budget else job.budget
                jobs[group, f"{i}_{version}", job.goal] = binary, job, budget

    def trial(_, key, ns):
        binary, job, budget = jobs[key]
        data = sample(binary, (job.case, job.fallback, job.goal), ns,
                      budget=budget, extra=(job.cuts, "128"))
        if data[1][0] != "met":
            raise ValueError(f"Unmatched goal for {key} on {binary}: {data[1]}")
        return data

    run(before, output, repeats, target_ms, workloads=jobs, sample_case=trial)
    with (output / "results.csv").open() as stream:
        results = {(r["case"], r["method"]): r for r in csv.DictReader(stream)}
    with (output / "samples.csv").open() as stream:
        times = {(r["case"], r["method"], int(r["round"])): int(r["elapsed_ns"]) / int(r["solves"])
                 for r in csv.DictReader(stream)}
    with (output / "timing.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(("group", "case", "fallback", "bits", "cuts_over_128", "old_cap", "new_cap",
                         "old_bits", "new_bits", "old_calls", "new_calls", "old_us", "new_us",
                         "ratio_q1", "ratio_median", "ratio_q3"))
        for group, requests in CASES.items():
            for i, job in enumerate(requests):
                a, b = f"{i}_old", f"{i}_new"
                ratios = [times[group, b, r] / times[group, a, r] for r in range(1, repeats + 1)]
                quartiles = quantiles(ratios, n=4, method="inclusive")
                writer.writerow((group, job.case, job.fallback, job.goal, job.cuts, job.old_budget or job.budget,
                                 job.budget, *(results[group, k][f] for f in ("achieved", "calls", "median_us")
                                              for k in (a, b)), *(round(q, 4) for q in quartiles)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cpu", type=int, default=min(os.sched_getaffinity(0)))
    parser.add_argument("--repeats", type=int, default=21)
    parser.add_argument("--target-ms", type=int, default=20)
    args = parser.parse_args()
    if args.repeats < 3 or args.target_ms < 1:
        parser.error("Choose at least three repeats and a positive sample duration.")
    os.sched_setaffinity(0, {args.cpu})
    compare(args.before.resolve(), args.after.resolve(), args.output, args.repeats, args.target_ms)


if __name__ == "__main__":
    main()
