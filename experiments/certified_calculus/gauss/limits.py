"""Isolate the truncation and stored precision limits with exact witnesses."""

import argparse
import csv
from fractions import Fraction
from pathlib import Path
import subprocess
from typing import NamedTuple

from measure import check


BUDGET = 1023
GOALS = {
    "exp": (80, 104, 105, 106, 107, 112, 120, 122, 123, 124, 128, 144, 153, 154, 155),
    "pole": (80, 86, 88, 89, 90, 91, 92, 96, 112, 120, 128, 136, 144),
    "cut": (80, 96, 104, 105, 106, 107, 108, 120, 124, 128, 144, 154),
}


class Counts(NamedTuple):
    retained: int
    previews: int
    expansions: int
    upgrades: int
    promotions: int


def inspect(binary, name, goals, *, budget=BUDGET, keep=False, patience=0, lookahead=True, selection=None):
    monitor = patience > 0
    if selection and not (monitor and lookahead):
        raise ValueError("The ellipse comparison requires the monitored baseline")
    options = ["--retain"] if keep else []
    if monitor:
        flag = "--monitor" if lookahead else "--blind"
        options = ["--" + selection if selection else flag, str(patience)]
    lines = subprocess.check_output(
        [binary, name, str(budget), *map(str, goals), *options], text=True, timeout=90,
    ).splitlines()
    if len(lines) != 3 * len(goals):
        raise ValueError(f"Incomplete output from {binary}")
    for i, goal in enumerate(goals):
        meta, a, b = lines[3*i:3*i+3]
        order, requested, *counts = map(int, meta.split())
        width_a, tries, ok, extra, width_b, plain_tries, plain_ok, plain_extra = counts[:8]
        pa, pb, ea, eb, ua, ub, moves_a, moves_b = counts[8:]
        if requested != goal:
            raise ValueError(f"Wrong goal in {meta}")
        for method, proof, width, probes, accepted, stats in (
            ("adaptive", a, width_a, tries, ok, Counts(extra, pa, ea, ua, moves_a)),
            ("gauss_range", b, width_b, plain_tries, plain_ok, Counts(plain_extra, pb, eb, ub, moves_b)),
        ):
            retained, previews, expansions, upgrades, promotions = stats
            if proof.startswith("gap "):
                status, calls, precision, left, right = proof.split()
                calls, precision = int(calls), int(precision)
                lower = Fraction(1, 256) if name in ("pole", "cut") else 0
                if calls != budget or precision < max(32, goal + 16) or not lower <= Fraction(left) < Fraction(right) <= 1:
                    raise ValueError(f"Invalid gap in {proof}")
                achieved = None
            else:
                status, achieved, calls, precision = check(
                    (name, method, goal), proof.split(), budget, monitor=monitor,
                )
            certificates = probes + previews
            if not 0 <= promotions <= certificates:
                raise ValueError(f"Inconsistent promotion count in {meta}")
            if not 0 <= upgrades <= min(accepted, expansions) or expansions > certificates // 2:
                raise ValueError(f"Inconsistent ellipse counts in {meta}")
            if expansions and not selection:
                raise ValueError(f"Unexpected expansion in {meta}")
            if not (0 <= retained <= certificates - expansions - accepted
                    and certificates + 4 * accepted + order * retained <= calls):
                raise ValueError(f"Inconsistent panel counts in {meta}")
            if previews and not (monitor and lookahead):
                raise ValueError(f"Unexpected preview in {meta}")
            if status == "plateau" and not (retained or upgrades):
                raise ValueError(f"Early stop without a retained or expanded panel in {meta}")
            if retained and not (keep or monitor):
                raise ValueError(f"Unexpected retained panel in {meta}")
            row = (name, method, goal, order, width, budget, status, achieved,
                   calls, precision, probes, accepted)
            yield row, proof, stats


def sweep(folder, selection):
    goals = GOALS
    orders = (28, 40)
    if selection:
        orders = (40,)
        goals = {k: sorted(set(v) | {111, 112, 113}) for k, v in GOALS.items()}
        goals["scaled"] = (80, 88, 89, 90, 92, 93, 94, 96, 104, 111, 112, 113, 120)
    for order in orders:
        controls = {}
        for bits in (128, 192):
            for name, targets in goals.items():
                for row, proof, _ in inspect(folder / f"limits_{order}_{bits}", name, targets):
                    if row[3:5] != (order, bits):
                        raise ValueError(f"Wrong fixed table for {row}")
                    controls[row[:5]] = proof
                    yield row + ("fixed", "") if selection else row
        if not selection:
            continue
        for name, targets in goals.items():
            for row, proof, _ in inspect(folder / "limits_dual", name, targets):
                key = row[:5]
                # Mixed grids can produce different valid endpoints. Check
                # every witness independently and keep exact matches visible.
                if row[6] != "met" and any(controls[key[:4] + (w,)].startswith("met ") for w in (128, 192)):
                    raise ValueError(f"Selection missed a reachable goal for {row}")
                yield row + ("dual", int(controls[key] == proof))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--selection", action="store_true")
    args = parser.parse_args()
    rows = list(sweep(args.folder, args.selection))
    filename = "selection_limits.csv" if args.selection else "limits.csv"
    with (args.folder / filename).open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        header = ("case", "method", "goal", "max_order", "table_bits", "budget",
                  "stop", "achieved", "calls", "precision", "probes", "gauss_bounds")
        writer.writerow(header + ("build", "matches_fixed") if args.selection else header)
        writer.writerows(rows)
    print(f"Verified {len(rows)} table and fallback witnesses")
