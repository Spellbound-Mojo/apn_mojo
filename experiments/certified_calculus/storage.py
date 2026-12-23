"""Measure requested bytes at matched accuracy and across capacity boundaries."""

import argparse
import csv
from pathlib import Path
import subprocess

from measure import BUDGET, INTEGRALS, cases, check


def workloads():
    for case in cases():
        if case[0] in INTEGRALS:
            yield case, BUDGET
    yield ("exp", "fallback", 40), BUDGET
    yield ("exp", "few", 40), BUDGET
    yield ("exp", "rare", 40), BUDGET
    # A full binary tree with L leaves contains 2L - 1 nodes. For complete
    # Simpson panels we need 2L + 1 distinct points and 2L - 1 derivatives.
    # x**5 still needs refinement after 16,385 leaves under both rules.
    for leaves in (1024, 2048, 4095, 4096, 4097, 8191, 8192, 8193, 16383, 16384, 16385):
        for rule, calls in (("range", 2 * leaves - 1), ("simpson", 4 * leaves)):
            yield ("fifth", rule, 80), calls


def command(binary, case, budget):
    return [binary, *map(str, case), str(budget)]


def profile(binary, case, budget):
    output = subprocess.check_output(command(binary, case, budget), text=True, timeout=90)
    tree_first, cache_first, witness = output.strip().splitlines()
    a, b = (tuple(map(int, line.split())) for line in (tree_first, cache_first))
    if a[:-1] != b[:-1]:
        raise ValueError(f"Order-dependent allocations for {case}: {a}, {b}")
    nodes, reserved, points, peak, live, cache_only = a
    tree_only = b[-1]
    shared = live - tree_only - cache_only
    status, bits, calls, working = check(case, witness.split(), budget)
    if not (peak >= live >= tree_only >= reserved > 0 and shared >= 0 and cache_only >= 0):
        raise ValueError((case, a, b))
    if nodes % 2 != 1 or (case[1] == "range" and (cache_only or points or shared)):
        raise ValueError((case, a, b))
    if budget != BUDGET:
        leaves = (nodes + 1) // 2
        if calls != budget or (case[1] == "simpson" and (calls != 4 * leaves or points != nodes + 2)):
            raise ValueError((case, budget, witness))
    return (*case, budget, status, bits, calls, working, nodes, points, reserved,
            tree_only, cache_only, shared, live, peak), witness


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, default=Path("build/storage/probe"))
    parser.add_argument("--worker", type=Path, default=Path("build/measure"))
    parser.add_argument("--output", type=Path, default=Path("build/storage/results.csv"))
    args = parser.parse_args()
    rows = []
    for case, budget in workloads():
        row, witness = profile(args.probe, case, budget)
        # Compare with a separately compiled worker without allocation hooks.
        reference = subprocess.check_output([*command(args.worker, case, budget), "1"],
                                            text=True, timeout=90).strip().splitlines()[-1]
        if witness != reference:
            raise ValueError((case, budget, witness, reference))
        rows.append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("case", "method", "goal", "budget", "stop", "achieved", "calls", "precision",
                         "nodes", "points", "node_buffer", "tree_only", "cache_only", "shared", "live", "peak"))
        writer.writerows(rows)
    print(f"Verified {len(rows)} profiles in both release orders and against the ordinary worker.")


if __name__ == "__main__":
    main()
